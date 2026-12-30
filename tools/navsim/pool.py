"""Index trusted NAVSIM logs without loading future sensor data or using auxiliary GT."""
import hashlib
import math
import pickle
import random
from collections import Counter

import yaml
from pyquaternion import Quaternion

from aplad.navsim_initial import classify, select_initial


def candidates(root, data, seed, val_logs, limit):
    cfg_file = root / "navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml"
    cfg = yaml.load(cfg_file.read_bytes(), Loader=yaml.CSafeLoader)
    history, future = cfg["num_history_frames"], cfg["num_future_frames"]
    length = history + future
    allowed = set(cfg["tokens"])
    logs = data / "navsim_logs/trainval"
    sensors = data / "sensor_blobs/trainval"
    names = sorted(name for name in cfg["log_names"] if (logs / (name + ".pkl")).is_file()
                   and (sensors / name / "MergedPointCloud").is_dir())
    random.Random(seed).shuffle(names)
    groups = {"train": [], "val": []}
    usable = 0
    for name in names:
        with (logs / (name + ".pkl")).open("rb") as stream:
            frames = pickle.load(stream)
        rows = []
        next_start = 0
        for start in range(0, len(frames) - length + 1, cfg["frame_interval"]):
            if start < next_start:
                continue
            frame = frames[start + history - 1]
            if frame["token"] not in allowed or (cfg["has_route"] and not frame["roadblock_ids"]):
                continue
            if name != frame["log_name"]:
                raise ValueError("unexpected log identifier")
            files = [frame["lidar_path"]] + [frame["cams"][cam]["data_path"]
                                             for cam in ("CAM_F0", "CAM_L0", "CAM_R0")]
            if not all((sensors / f).is_file() and (sensors / f).stat().st_size for f in files):
                continue
            window = frames[start:start + length]
            group, speed = classify([math.hypot(*x["ego_dynamic_state"][:2]) for x in window],
                                    [Quaternion(x["ego2global_rotation"]).yaw_pitch_roll[0]
                                     for x in window])
            rows.append(dict(log_name=name, token=frame["token"], start=start,
                             group=group, speed=speed, location=frame["map_location"]))
            next_start = start + length
        if rows:
            groups["val" if usable < val_logs else "train"].extend(rows)
            usable += 1
        if limit and usable >= limit:
            break
    if not groups["train"] or not groups["val"]:
        raise ValueError("Empty split; need more complete navtrain logs")
    meta = dict(history=history, future=future, eligible_logs=len(names), used_logs=usable,
                filter_sha256=hashlib.sha256(cfg_file.read_bytes()).hexdigest())
    return groups, meta


def make_manifest(root, data, seed, val_logs, limit, fraction, val_count):
    groups, meta = candidates(root, data, seed, val_logs, limit)
    train, val = groups["train"], groups["val"]
    budget = round(fraction * len(train))
    selected = select_initial(train, budget)
    holdout = random.Random(seed + 1).sample(val, min(val_count, len(val)))
    if set(x["log_name"] for x in selected) & set(x["log_name"] for x in holdout):
        raise ValueError("overlapping logs")
    meta.update(pool=len(train), val_pool=len(val), budget=budget, val_count=len(holdout),
                groups=dict(Counter(x["group"] for x in selected)),
                train_logs=sorted({x["log_name"] for x in train}),
                val_logs=sorted({x["log_name"] for x in val}))
    print("pool", {k: v for k, v in meta.items() if not isinstance(v, list)}, flush=True)
    return dict(meta=meta, train=selected, val=holdout)
