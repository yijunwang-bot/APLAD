"""Check cached planning targets against logs, then freeze an unseen navtrain holdout."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import pickle
import random

import cv2
import numpy as np
from pyquaternion import Quaternion
import torch

from cold_start import cache_splits, save_json, settings
from pool import candidates

SEED = 20261212


def drive(name):
    return name.rsplit("_", 2)[0]


def balanced_holdout(rows, excluded, limit=48):
    buckets = defaultdict(list)
    for row in rows:
        name = drive(row["log_name"])
        if name not in excluded:
            buckets[name].append(row)
    rng = random.Random(SEED)
    for group in buckets.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < limit:
        active = sorted(k for k, group in buckets.items() if group)
        if not active:
            break
        rng.shuffle(active)
        selected.extend(buckets[k].pop() for k in active[:limit-len(selected)])
    if not selected or len({x["token"] for x in selected}) != len(selected):
        raise ValueError("Empty or duplicate fresh holdout")
    return selected


def audit(data, m0, parent, update):
    if parent["val"] != update["val"]:
        raise ValueError("Validation list changed")
    rows = parent["val"]
    seen = parent["train"] + update["train"]
    by_log = defaultdict(list)
    for i, row in enumerate(rows):
        by_log[row["log_name"]].append((i, row))
    report = {"windows": len(rows), "logs": len(by_log), "samples": []}
    for key, fn in (("token", lambda r: r["token"]), ("log", lambda r: r["log_name"]),
                    ("drive", lambda r: drive(r["log_name"]))):
        report[key + "_overlap"] = sorted(set(map(fn, seen)) & set(map(fn, rows)))

    for log, offsets in by_log.items():
        with (data / "navsim_logs/trainval" / (log + ".pkl")).open("rb") as f:
            frames = pickle.load(f)
        for i, row in offsets:
            start = row["start"] + parent["meta"]["history"] - 1
            window = frames[start:start+9]
            anchor = window[0]
            if len(window) != 9 or anchor["token"] != row["token"] or any(x["log_name"] != log for x in window):
                raise ValueError("Anchor/log mismatch")
            # NAVSIM timestamps in microseconds. Preserve jitter rather than assume exact 2 Hz.
            gaps = np.diff([int(x["timestamp"]) for x in window]) / 1e6
            center = np.asarray(anchor["ego2global_translation"], dtype=float)[:2]
            yaw = Quaternion(anchor["ego2global_rotation"]).yaw_pitch_roll[0]
            c, s = math.cos(yaw), math.sin(yaw)
            future = np.array([x["ego2global_translation"][:2] for x in window[1:]], dtype=float)
            relative = (future - center) @ np.array([[c, -s], [s, c]])
            features, targets = torch.load(m0 / "val" / f"{i:05d}.pt", map_location="cpu", weights_only=True)
            errors = np.linalg.norm(targets["trajectory"].numpy()[:, :2] - relative, axis=1)
            dynamic = np.asarray(anchor["ego_dynamic_state"], dtype=float)[:4]
            status_error = np.abs(features["status_feature"][-4:].numpy() - dynamic).max()
            report["samples"].append(dict(index=i, log_name=log, token=row["token"],
                                           max_xy_error_m=float(errors.max()),
                                           max_status_error=float(status_error), gaps_s=gaps.tolist(),
                                           horizon_s=float(gaps.sum())))
    checks = report["samples"]
    report["max_xy_error_m"] = max(r["max_xy_error_m"] for r in checks)
    report["max_status_error"] = max(r["max_status_error"] for r in checks)
    gaps = [dt for r in checks for dt in r["gaps_s"]]
    report["dt_min_s"], report["dt_max_s"] = min(gaps), max(gaps)
    report["nonmonotonic_intervals"] = sum(dt <= 0 for dt in gaps)
    report["outside_0.5_plus_minus_0.05s"] = sum(abs(dt - .5) > .05 for dt in gaps)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("m0", "d1", "navsim", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = args.navsim / "data"
    parent = json.loads((args.m0 / "manifest.json").read_text())
    update = json.loads((args.d1 / "manifest.json").read_text())
    fresh = args.out / "fresh"
    dest = args.out / "audit_val.json"
    if fresh.exists() or dest.exists():
        raise FileExistsError("Use an unused output directory")
    report = audit(data, args.m0, parent, update)
    save_json(dest, report)
    print("Original validation:", {k: v for k, v in report.items() if k != "samples"}, flush=True)
    excluded = set(map(drive, parent["meta"]["train_logs"] + parent["meta"]["val_logs"]))
    excluded.update(drive(row["log_name"]) for row in update["train"])
    pool, meta = candidates(args.navsim, data, SEED, 1, 0)
    if meta["filter_sha256"] != parent["meta"]["filter_sha256"]:
        raise ValueError("Unexpected navtrain filter")
    selected = balanced_holdout(pool["train"] + pool["val"], excluded)
    prior = {r["token"] for r in parent["val"] + parent["train"] + update["train"]}
    if prior & {r["token"] for r in selected}:
        raise ValueError("Held-out anchor overlap")
    meta.update(seed=SEED, val_count=len(selected), excluded_drives=len(excluded),
                selected_drives=len({drive(r["log_name"]) for r in selected}),
                val_logs=sorted({r["log_name"] for r in selected}),
                groups=dict(Counter(r["group"] for r in selected)))
    manifest = dict(meta=meta, val=selected)
    fresh.mkdir()
    save_json(fresh / "manifest.json", manifest)
    print("Fresh validation:", {k: v for k, v in meta.items() if k != "val_logs"}, flush=True)
    cache_splits(data, fresh, manifest, *settings(), ("val",))


if __name__ == "__main__":
    main()
