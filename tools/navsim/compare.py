"""A single log-isolated increment from an existing NAVSIM M0 (CPU pilot)."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import cv2
import torch

from cold_start import cache_splits, settings, save_json
from pool import candidates
from framework.strategies.navsim_masks import make_masks, check_masks


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_parent(m0):
    report = json.loads((m0 / "result.json").read_text())
    for name, key in (("M0.pt", "checkpoint_sha256"), ("manifest.json", "manifest_sha256")):
        if sha(m0 / name) != report[key]:
            raise ValueError("M0 artifact mismatch: " + name)
    return report


def prepare(args, parent, report):
    old = parent["meta"]
    excluded = {x.rsplit("_", 2)[0] for x in old["train_logs"] + old["val_logs"]}
    data = args.navsim / "data"
    pools, meta = candidates(args.navsim, data, args.seed, len(old["val_logs"]), 0)
    if meta["filter_sha256"] != old["filter_sha256"]:
        raise ValueError("M0 and D1 require the same navtrain filter")
    rows = [r for split in pools.values() for r in split
            if r["log_name"].rsplit("_", 2)[0] not in excluded]
    selected = random.Random(args.seed).sample(rows, args.count)
    if {r["token"] for r in selected} & {r["token"] for r in parent["train"] + parent["val"]}:
        raise ValueError("M0 and D1 anchor overlap")
    masks = make_masks(selected, seed=args.seed)
    check_masks(selected, masks)
    meta.update(seed=args.seed, pool=len(rows), windows=len(selected),
                selected_logs=len({r["log_name"] for r in selected}),
                groups=dict(Counter(r["group"] for r in selected)),
                m0_sha256=report["checkpoint_sha256"], parent_sha256=report["manifest_sha256"])
    manifest = dict(meta=meta, train=selected, masks=masks, val=parent["val"])
    args.out.mkdir(parents=True, exist_ok=False)
    print("D1", meta)
    save_json(args.out / "manifest.json", manifest)
    cfg, sampling = settings()
    cache_splits(data, args.out, manifest, cfg, sampling, ("train",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--navsim", type=Path, required=True)
    parser.add_argument("--m0", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", default=100, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch", default=10, type=int)
    parser.add_argument("--lr", default=1e-5, type=float)
    args = parser.parse_args()
    print("cpu", sys.executable, torch.__version__, torch.get_num_threads(), "pid", os.getpid())
    cv2.setNumThreads(1)
    report = check_parent(args.m0)
    parent = json.loads((args.m0 / "manifest.json").read_text())
    if args.action == "prepare":
        prepare(args, parent, report)
    else:
        from partial_training import compare
        manifest = json.loads((args.out / "manifest.json").read_text())
        meta = manifest["meta"]
        if (meta["m0_sha256"] != report["checkpoint_sha256"] or
                meta["parent_sha256"] != report["manifest_sha256"] or manifest["val"] != parent["val"]):
            raise ValueError("Unexpected parent or holdout")
        check_masks(manifest["train"], manifest["masks"])
        compare(args, manifest, report, sha, *settings())


if __name__ == "__main__":
    main()
