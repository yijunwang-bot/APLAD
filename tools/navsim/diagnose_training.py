"""D1 causal checks. All updates start from M0. Never update on validation samples."""
import argparse
import json
import math
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import torch
from torch.utils.data import default_collate
from navsim.agents.transfuser.transfuser_loss import _agent_loss, transfuser_loss

from cold_start import settings, save_json
from partial_training import load_model, data, metrics
from partial_loss import partial_loss, visible
from training import _loader
from compare import check_parent, sha


def read(path):
    return json.loads(path.read_text())


def validate(args):
    protocol = read(args.d1 / "protocol.json")
    parent = check_parent(args.m0)
    manifest = read(args.d1 / "manifest.json")
    initial = read(args.m0 / "manifest.json")
    if (sha(args.d1 / "manifest.json") != protocol["manifest"]
            or parent["checkpoint_sha256"] != protocol["parent"]
            or manifest["val"] != initial["val"]
            or sorted(protocol["order"]) != list(range(len(manifest["train"])))):
        raise ValueError("Invalid split, order or parent")
    sets = [{row["log_name"].rsplit("_", 2)[0] for row in split}
            for split in (initial["train"], initial["val"], manifest["train"])]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("Shared driving sessions")
    previous = read(args.d1 / "verified.json")
    for arm in ("P", "F"):
        if sha(args.d1 / (arm + ".pt")) != previous[arm]["sha256"]:
            raise ValueError("Checkpoint mismatch")
    return protocol


def batches(args, protocol):
    order = protocol["order"]
    b = protocol["batch"]
    for start in range(0, len(order), b):
        x, y = zip(*(data(args.d1, i) for i in order[start:start+b]))
        yield default_collate(x), list(y)


def loss(pred, targets, cfg, arm):
    if arm == "F_native":
        return transfuser_loss(default_collate(targets), pred, cfg)
    if arm.startswith("P_"):
        return partial_loss(pred, [visible(y, "P") for y in targets], {"D": 0., "M": 0.}, cfg)
    if arm in ("F_no_box", "F_no_cls"):
        # Both use identical matching costs; omit one supervised term after matching.
        fixed = partial_loss(pred, [visible(y, "M") for y in targets], {"D": 0., "M": 1.}, cfg)
        terms = []
        keys = ("agent_labels", "agent_states")
        for i, y in enumerate(targets):
            cls, box = _agent_loss({k: y[k][None] for k in keys},
                                   {k: pred[k][i:i+1] for k in keys}, cfg)
            terms.append(cfg.agent_class_weight * cls if arm == "F_no_box" else cfg.agent_box_weight * box)
        return fixed + torch.stack(terms).mean()
    full = partial_loss(pred, targets, {"D": 1., "M": 1.}, cfg)
    if arm == "F_det01":
        # Scale only the detection contribution; keep the Hungarian assignment fixed.
        no_det = partial_loss(pred, [visible(y, "M") for y in targets], {"D": 0., "M": 1.}, cfg)
        return no_det + (full - no_det) * 0.1
    return full


def detach_queries(module, inputs):
    return (inputs[0].detach(),)


def fit(args, protocol, arm):
    seed = protocol["seed"]
    high = arm.endswith("_lr10")
    lr = protocol["lr"] * (10 if high else 1)
    clip = not arm.endswith("_noclip")
    cfg, sampling = settings()
    torch.manual_seed(seed)
    model = load_model(args.m0 / "M0.pt", cfg, sampling)
    model.train()
    if arm == "F_detached":
        model._agent_head.register_forward_pre_hook(detach_queries)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    torch.manual_seed(seed)
    stats = []
    start = time.monotonic()
    print("start", arm, os.getpid(), flush=True)
    for x, targets in batches(args, protocol):
        opt.zero_grad(set_to_none=True)
        pred = model(x)
        error = loss(pred, targets, cfg, arm)
        if not torch.isfinite(error):
            raise ValueError("Nonfinite error")
        error.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5. if clip else math.inf,
                                              error_if_nonfinite=True)
        opt.step()
        stats.append([error.item(), norm.item()])
        if len(stats) in (1, 5, 10):
            print(arm, len(stats), stats[-1], flush=True)
    details = dict(name=arm, pid=os.getpid(), lr=lr, clip=clip, trace=stats,
                   seconds=time.monotonic()-start, protocol=protocol)
    path = args.out / (arm + ".pt")
    torch.save(dict(model=model.state_dict(), metadata=details), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    del opt, model, pred, error
    val = _loader(args.m0, read(args.m0 / "manifest.json"), "val", 7)
    measured = metrics(load_model(path, cfg, sampling), val)
    save_json(args.out / (arm + ".json"), dict(**details, **measured, sha256=sha(path)))
    print("verified", arm, measured["ade_m"], measured["fde_m"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("m0", "d1", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("arms", nargs="+", choices=[
        "F_det01", "F_native", "F_detached", "P_noclip", "F_noclip", "P_lr10", "F_lr10",
        "P_repeat", "F_repeat", "F_no_cls", "F_no_box"])
    args = parser.parse_args()
    protocol = validate(args)
    if len(set(args.arms)) != len(args.arms) or any((args.out / (arm+".pt")).exists() for arm in args.arms):
        raise FileExistsError("Use an unused arm or output directory")
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(fit, args, protocol, arm) for arm in args.arms]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
