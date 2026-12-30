"""Native NAVSIM TransFuser forward and loss; CPU pilot with strict reload."""
import hashlib
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import timm
import torch
from torch.utils.data import DataLoader

from navsim.agents.transfuser.transfuser_loss import transfuser_loss
from navsim.agents.transfuser.transfuser_model import TransfuserModel


def _model(sampling, cfg):
    # NAVSIM hard-codes a pretrained download; this pilot is offline and trains from scratch.
    factory = timm.create_model

    def offline(*args, **kwargs):
        kwargs["pretrained"] = False
        return factory(*args, **kwargs)

    with patch.object(timm, "create_model", side_effect=offline):
        return TransfuserModel(sampling, cfg)


def _loader(out, manifest, split, batch):
    directory = out / split
    count = json.loads((directory / "summary.json").read_text())["samples"]
    if count != len(manifest[split]) or not count:
        raise ValueError("Cache incomplete")
    samples = [torch.load(directory / f"{i:05d}.pt", map_location="cpu", weights_only=True)
               for i in range(count)]
    return DataLoader(samples, batch_size=batch, shuffle=(split == "train"), num_workers=0)


@torch.no_grad()
def evaluate(model, loader, cfg):
    model.eval()
    errors, loss_sum = [], 0.0
    for features, targets in loader:
        pred = model(features)
        loss = transfuser_loss(targets, pred, cfg)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        dist = torch.linalg.vector_norm(pred["trajectory"][..., :2] - targets["trajectory"][..., :2], dim=-1)
        errors.append(dist.double())
        loss_sum += float(loss) * len(dist)
    all_errors = torch.cat(errors)
    return dict(samples=len(all_errors), ade_m=all_errors.mean().item(),
                fde_m=all_errors[:, -1].mean().item(), loss=loss_sum / len(all_errors))


def train(args, model, loader, cfg):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    started = time.monotonic()
    steps = seen = 0
    for epoch in range(args.epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = transfuser_loss(y, model(x), cfg)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            seen += len(y["trajectory"])
            elapsed = time.monotonic() - started
            print("epoch", epoch+1, "step", steps, "loss", round(loss.item(), 4),
                  "norm", round(norm.item(), 4), "samples/s", round(seen/elapsed, 3))
    return dict(steps=steps, examples=seen, seconds=elapsed, per_second=seen/elapsed)


def fit_or_eval(args, cfg, sampling):
    manifest_file = args.out / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    path = args.out / "M0.pt"
    val = _loader(args.out, manifest, "val", args.batch)
    model = _model(sampling, cfg)
    if args.action == "train":
        if path.exists():
            raise FileExistsError(path)
        baseline = evaluate(model, val, cfg)
        print("initial", baseline)
        stats = train(args, model, _loader(args.out, manifest, "train", args.batch), cfg)
        final = evaluate(model, val, cfg)
        print("trained", final)
        metadata = dict(manifest_sha256=digest, model="TransfuserModel", static_layers=[1, 2, 3],
                        initialization="random", epochs=args.epochs, seed=args.seed, lr=args.lr,
                        batch=args.batch, initial=baseline, trained=final, training=stats)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), metadata=metadata), tmp)
        tmp.rename(path)
        del model
        model = _model(sampling, cfg)

    saved = torch.load(path, weights_only=True, map_location="cpu")
    report = saved["metadata"]
    if report["manifest_sha256"] != digest:
        raise ValueError("M0 is for another split")
    model.load_state_dict(saved["model"], strict=True)
    if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint parameters")
    check = evaluate(model, val, cfg)
    for key, expected in report["trained"].items():
        if not math.isclose(check[key], expected, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"Reloaded {key} changed: {check[key]} vs {expected}")
    report["reloaded"] = check
    report["tensors"] = len(saved["model"])
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    report["checkpoint_sha256"] = sha.hexdigest()
    print("verified", report)
    (args.out / ("result.json" if args.action == "train" else "recheck.json")).write_text(
        json.dumps(report, allow_nan=False, indent=2))
