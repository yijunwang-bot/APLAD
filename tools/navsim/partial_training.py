"""Paired CPU comparison with fixed order, verified parent and held-out metrics."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import math
import multiprocessing
import os
import random
import time

import torch
from torch.utils.data import default_collate
from navsim.agents.transfuser.transfuser_loss import transfuser_loss

from cold_start import save_json, settings
from training import _loader, _model
from partial_loss import partial_loss, proportions, visible


def load_model(path, cfg, sampling):
    model = _model(sampling, cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    if not all(torch.isfinite(p).all() for p in state.values()):
        raise ValueError("Nonfinite checkpoint")
    model.load_state_dict(state, strict=True)
    return model


def data(out, index):
    return torch.load(out / "train" / f"{index:05d}.pt", map_location="cpu", weights_only=True)


def audit(model, out, cfg):
    """Poison hidden GT on a real mixed batch. Check loss, every gradient and AdamW step."""
    samples = [data(out, i) for i in range(4)]
    x = default_collate([s[0] for s in samples])
    labels = [s[1] for s in samples]
    rights = ["D", "M", "P", "DM"]
    pi = proportions(rights)
    model.eval()
    original = {k: v.clone() for k, v in model.state_dict().items()}

    def run(poison):
        model.load_state_dict(original)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        opt.zero_grad(set_to_none=True)
        targets = []
        for label, right in zip(labels, rights):
            raw = dict(label)
            if poison and "D" not in right:
                raw["agent_states"] = torch.full_like(raw["agent_states"], float("nan"))
                raw["agent_labels"] = ~raw["agent_labels"].bool()
            if poison and "M" not in right:
                raw["bev_semantic_map"] = torch.full_like(raw["bev_semantic_map"], 999)
            targets.append(visible(raw, right))
        pred = model(x)
        loss = partial_loss(pred, targets, pi, cfg)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite audit loss")
        loss.backward()
        grads = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        return loss.item(), grads

    value, grads = run(False)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    second, other = run(True)
    if value != second or any(not torch.equal(v, state[k]) for k, v in model.state_dict().items()):
        raise ValueError("Hidden label changed loss or state")
    for a, b in zip(grads, other):
        if a is None and b is None:
            continue
        if a is None or b is None or not torch.equal(a, b):
            raise ValueError("Hidden label changed gradients")
    del grads, other, state
    model.load_state_dict(original)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        pred = model(x)
        single = {k: v[:1] for k, v in pred.items()}
        ref = transfuser_loss(default_collate(labels[:1]), single, cfg)
        full = partial_loss(single, labels[:1], dict(D=1., M=1.), cfg)
        torch.testing.assert_close(ref, full)
        plan = partial_loss(pred, [visible(y, "P") for y in labels], pi, cfg)
        expected = cfg.trajectory_weight * torch.nn.functional.l1_loss(
            pred["trajectory"], default_collate(labels)["trajectory"])
        torch.testing.assert_close(plan, expected)
        for task in ("D", "M"):
            ys = [visible(y, task) for y in labels]
            changed = [dict(y) for y in ys]
            for y in changed:
                if task == "M":
                    y["bev_semantic_map"] = (y["bev_semantic_map"] + 1) % 4
                else:
                    y["agent_labels"] = ~y["agent_labels"].bool()
            if partial_loss(pred, ys, pi, cfg) == partial_loss(pred, changed, pi, cfg):
                raise ValueError("Visible target has no effect")
    return dict(hidden_loss_grad_state_equal=True, visible_D_M_sensitive=True,
                full_single_native=True, all_hidden_plan_only=True, mixed_loss=value)


def vehicle_counts(pred, targets):
    """Pilot metric only: greedy center matching within 2 m, confidence >= 0.5."""
    matched = predicted = actual = 0
    for boxes, logits, truth, valid in zip(pred["agent_states"], pred["agent_labels"],
                                           targets["agent_states"], targets["agent_labels"]):
        centers = truth[valid.bool(), :2]
        actual += len(centers)
        free = torch.ones(len(centers), dtype=torch.bool)
        for i in torch.argsort(logits, descending=True, stable=True):
            if logits[i] < 0:
                break
            predicted += 1
            if free.any():
                distances = torch.linalg.vector_norm(centers - boxes[i, :2], dim=1)
                distance, j = distances.masked_fill(~free, float("inf")).min(dim=0)
                if distance <= 2:
                    matched += 1
                    free[j] = False
    return matched, predicted, actual


@torch.no_grad()
def metrics(model, loader):
    model.eval()
    tp = n_pred = n_gt = 0
    errors, confusion = [], torch.zeros((4, 4), dtype=torch.long)
    for x, y in loader:
        pred = model(x)
        batch_tp, batch_preds, batch_gt = vehicle_counts(pred, y)
        tp += batch_tp
        n_pred += batch_preds
        n_gt += batch_gt
        xy = pred["trajectory"][..., :2] - y["trajectory"][..., :2]
        errors.append(torch.linalg.vector_norm(xy, dim=-1).double())
        ids = 4 * y["bev_semantic_map"].long() + pred["bev_semantic_map"].argmax(1)
        confusion += torch.bincount(ids.flatten(), minlength=16).reshape(4, 4)
    dist = torch.cat(errors)
    union = confusion.sum(0) + confusion.sum(1) - confusion.diag()
    iou = confusion.diag().double()[1:] / union[1:].clamp(min=1)
    return dict(ade_m=dist.mean().item(), fde_m=dist[:, -1].mean().item(),
                vehicles=dict(matched=tp, predicted=n_pred, actual=n_gt,
                              precision=tp/n_pred if n_pred else None,
                              recall=tp/n_gt if n_gt else None),
                miou=iou.mean().item(), iou=iou.tolist(),
                ade_each=dist.mean(1).tolist(), fde_each=dist[:, -1].tolist())


def train_arm(args, arm, manifest, order, signature):
    cfg, sampling = settings()
    masks = manifest["masks"][arm]
    pi = proportions(masks)
    torch.manual_seed(args.seed)
    model = load_model(args.m0 / "M0.pt", cfg, sampling)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    torch.manual_seed(args.seed)
    begin = time.monotonic()
    trace = []
    for start in range(0, len(order), args.batch):
        indices = order[start:start + args.batch]
        features, targets = [], []
        for i in indices:
            x, raw = data(args.out, i)
            features.append(x)
            targets.append(visible(raw, masks[i]))
        opt.zero_grad(set_to_none=True)
        pred = model(default_collate(features))
        loss = partial_loss(pred, targets, pi, cfg)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        trace.append(dict(step=len(trace)+1, loss=loss.item(), grad_norm=norm.item()))
        print(arm, "pid", os.getpid(), "step", len(trace), "seen", start+len(indices),
              "loss", round(loss.item(), 4), flush=True)
    elapsed = time.monotonic() - begin
    meta = dict(arm=arm, pi=pi, pid=os.getpid(), seconds=elapsed, trace=trace, **signature)
    tmp = args.out / (arm + ".tmp")
    torch.save(dict(model=model.state_dict(), metadata=meta), tmp)
    tmp.rename(args.out / (arm + ".pt"))
    return arm


def compare(args, manifest, report, sha, cfg, sampling):
    out = args.out
    if args.batch < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid training configuration")
    arms = list(manifest["masks"])
    order = list(range(len(manifest["train"])))
    random.Random(args.seed + 1000).shuffle(order)
    signature = dict(manifest=sha(out / "manifest.json"), parent=report["checkpoint_sha256"],
                     seed=args.seed, batch=args.batch, lr=args.lr, order=order)
    val = _loader(args.m0, manifest, "val", report["batch"])
    m0 = load_model(args.m0 / "M0.pt", cfg, sampling)
    baseline = metrics(m0, val)
    for key in ("ade_m", "fde_m"):
        if not math.isclose(baseline[key], report["reloaded"][key], rel_tol=1e-6):
            raise ValueError("M0 validation mismatch")
    if args.action == "run":
        if any((out / (arm + ".pt")).exists() for arm in arms):
            raise FileExistsError("Use a new experiment directory")
        checks = audit(m0, out, cfg)
        print("passed", checks, flush=True)
        save_json(out / "audit.json", checks)
        save_json(out / "protocol.json", signature)
        del m0
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(train_arm, args, arm, manifest, order, signature) for arm in arms]
            for job in jobs:
                print("saved", job.result(), flush=True)

    results = {"M0": baseline}
    for arm in arms:
        path = out / (arm + ".pt")
        meta = torch.load(path, weights_only=True, map_location="cpu")["metadata"]
        if any(meta[k] != v for k, v in signature.items()) or meta["arm"] != arm:
            raise ValueError("Unpaired checkpoint")
        score = metrics(load_model(path, cfg, sampling), val)
        print(arm, "ADE", score["ade_m"], "FDE", score["fde_m"], flush=True)
        results[arm] = dict(**score, sha256=sha(path), **meta)
    if args.action == "verify":
        original = json.loads((out / "results.json").read_text())
        for arm, metrics_before in original.items():
            for key, before in metrics_before.items():
                if before != results[arm][key]:
                    raise ValueError(f"Verification mismatch: {arm} {key}")
    save_json(out / ("results.json" if args.action == "run" else "verified.json"), results)
    print("verified", len(arms), "checkpoints", flush=True)
