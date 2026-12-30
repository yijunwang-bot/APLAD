"""CPU pilot: NAVSIM TransFuser, full planning/vehicle/static-map supervision."""
import argparse
import json
import os
from pathlib import Path
import pickle
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import timm
import torch

from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.agents.transfuser.transfuser_features import TransfuserFeatureBuilder, TransfuserTargetBuilder
from navsim.common.dataclasses import Scene, SensorConfig
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from pool import make_manifest


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def settings():
    cfg = TransfuserConfig()
    cfg.bev_semantic_classes = {i: value for i, value in cfg.bev_semantic_classes.items()
                                if value[0] in ("polygon", "linestring")}
    if set(cfg.bev_semantic_classes) != {1, 2, 3}:
        raise ValueError("Expected three NAVSIM static layers")
    cfg.num_bev_classes = 4
    return cfg, TrajectorySampling(time_horizon=4.0, interval_length=0.5)


def prepare(args, cfg, sampling):
    data = args.navsim / "data"
    manifest = make_manifest(args.navsim, data, args.seed, args.val_logs, args.logs,
                             args.fraction, args.val_count)
    save_json(args.out / "manifest.json", manifest)
    cache_splits(data, args.out, manifest, cfg, sampling, ("train", "val"))


def cache_splits(data, out, manifest, cfg, sampling, splits):
    """Prepare full benchmark labels once; mask them before supervised learning."""
    h, f = (manifest["meta"][k] for k in ("history", "future"))
    sensors = SensorConfig(cam_f0=[h-1], cam_l0=[h-1], cam_r0=[h-1], lidar_pc=[h-1],
                           cam_l1=False, cam_l2=False, cam_r1=False, cam_r2=False, cam_b0=False)
    inputs, labels = TransfuserFeatureBuilder(cfg), TransfuserTargetBuilder(sampling, cfg)
    for split in splits:
        by_log = defaultdict(list)
        for index, row in enumerate(manifest[split]):
            by_log[row["log_name"]].append((index, row))
        cache = out / split
        cache.mkdir()
        vehicles, pixels, count = 0, 0, 0
        for name, indices in by_log.items():
            with (data / "navsim_logs/trainval" / (name + ".pkl")).open("rb") as stream:
                frames = pickle.load(stream)
            for index, row in indices:
                start = row["start"]
                scene = Scene.from_scene_dict_list(frames[start:start+h+f], data / "sensor_blobs/trainval",
                                                   h, f, sensors)
                if scene.scene_metadata.initial_token != row["token"]:
                    raise ValueError("Anchor mismatch")
                x = inputs.compute_features(scene.get_agent_input())
                y = labels.compute_targets(scene)
                if not all(torch.isfinite(t).all() for t in (*x.values(), *y.values())):
                    raise ValueError("Nonfinite input/target: " + row["token"])
                if y["trajectory"].shape != (8, 3) or y["bev_semantic_map"].max() > 3:
                    raise ValueError("Invalid targets")
                vehicles += int(y["agent_labels"].sum())
                pixels += int(y["bev_semantic_map"].count_nonzero())
                torch.save((x, y), cache / f"{index:05d}.pt")
                count += 1
                if count == 1 or count % 16 == 0:
                    print(split, count, "vehicles", vehicles, "map_pixels", pixels)
        if not pixels or not vehicles:
            raise ValueError("Pilot needs nonempty map and detection targets")
        print("prepared", split, count, "vehicles", vehicles, "map_pixels", pixels)
        save_json(cache / "summary.json", dict(samples=count, vehicles=vehicles, map_pixels=pixels))


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--navsim", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logs", type=int, default=36)
    parser.add_argument("--val-logs", type=int, default=5)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--batch", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if min(args.val_count, args.val_logs, args.batch, args.epochs) < 1 or not 0 < args.fraction <= 1:
        parser.error("Expected positive counts and 0 < fraction <= 1")
    return args


def main():
    args = parse()
    print("python", sys.executable, "torch", torch.__version__, "timm", timm.__version__,
          "cpu_threads", torch.get_num_threads(), "pid", os.getpid())
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cfg, sampling = settings()
    if args.action == "prepare":
        args.out.mkdir(parents=True, exist_ok=False)
        save_json(args.out / "params.json", {k: str(v) for k, v in vars(args).items()})
        prepare(args, cfg, sampling)
    else:
        from training import fit_or_eval
        fit_or_eval(args, cfg, sampling)


if __name__ == "__main__":
    main()
