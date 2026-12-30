"""Shared VAD-Tiny protocol. Start with the experiment root as cwd."""
import hashlib
import ctypes
import json
import os
import sys
import types
import uuid
from pathlib import Path

import cv2
import mmcv.ops
import torch
from paths import VAD

# VAD references a legacy mmdet3d module now provided by mmcv-full.
legacy = types.ModuleType("mmdet3d.ops.roiaware_pool3d")
legacy.points_in_boxes_gpu = mmcv.ops.points_in_boxes_part
sys.modules[legacy.__name__] = legacy
import projects.mmdet3d_plugin
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

GROUPS = ("plan", "full", "det", "map", "motion", "random")
EPOCHS = (5, 10, 20, 30, 50)
INPUTS = Path("inputs")
RESNET = INPUTS / "resnet50-19c8e357.pth"
INITIAL = "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"
RUNS = Path("runs")
PARENT = RUNS / "m0/epoch_50.pth"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8388608), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
    tmp.replace(path)


def setup():
    expected = os.environ.get("EXPECTED_GPU_UUID")
    if expected:
        driver = ctypes.CDLL("libcuda.so.1")
        device, raw = ctypes.c_int(), ctypes.create_string_buffer(16)
        assert driver.cuInit(0) == 0 and torch.cuda.device_count() == 1
        assert driver.cuDeviceGet(ctypes.byref(device), 0) == 0
        assert driver.cuDeviceGetUuid(raw, device) == 0
        actual = "GPU-" + str(uuid.UUID(bytes=raw.raw))
        if actual != expected:
            raise RuntimeError("GPU mismatch: " + actual + " vs " + expected)
        print("Single GPU checked", actual)
    elif torch.cuda.is_available():
        raise RuntimeError("Use launch.py to verify the intended device")
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_random_seed(42, deterministic=True)


def config(split):
    cfg = mmcv.Config.fromfile(str(VAD / "projects/configs/VAD/VAD_tiny_e2e.py"))
    cfg.model.pretrained = dict(img=str(RESNET)) if split == "m0" else None
    cfg.model.pts_bbox_head.tot_epoch = cfg.total_epochs = cfg.runner.max_epochs = 50
    for part in ("train", "test", "val"):
        item = cfg.data[part]
        item.data_root = "data/nuscenes/"
        if part == "train":
            item.ann_file = str(INPUTS / split / "train.pkl")
            item.filter_empty_gt = False
        else:
            item.ann_file = "inputs/val/train.pkl"
            item.map_ann_file = "inputs/val/map_gt.json"
            item.test_mode = True
            item.pop("samples_per_gpu", None)
    return cfg


def manifest(split):
    spec = read(INPUTS / (split + ".json"))
    spec["audit"] = read(INPUTS / split / "audit.json")
    count = {"m0": 2813, "update": 2800, "val": 6019}[split]
    assert count == len(spec["samples"]) == spec["audit"]["count"]
    assert spec["audit"]["sha256"] == digest(INPUTS / split / "train.pkl")
    assert set(spec["scenes"]) == {v["scene_token"] for v in spec["samples"].values()}
    return spec


def model_for(cfg, checkpoint=None):
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    if checkpoint is None:
        assert digest(RESNET) == INITIAL
        model.init_weights()
        ref = torch.load(str(RESNET), map_location="cpu")
        actual = model.img_backbone.state_dict()
        assert len(ref) > 250
        assert all(torch.equal(actual[k], t) for k, t in ref.items() if not k.startswith("fc."))
        print("ImageNet backbone checked", INITIAL)
    else:
        ref = torch.load(str(checkpoint), map_location="cpu")["state_dict"]
        model.load_state_dict(ref, strict=True)
        actual = model.state_dict()
        assert all(torch.equal(actual[k], t) for k, t in ref.items())
        print("Loaded and verified", len(ref), "tensors", checkpoint)
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    return model


def dataset_for(split, cfg, spec):
    ds = build_dataset(cfg.data.test if split == "val" else cfg.data.train)
    assert len(ds) == len(spec["samples"])
    assert {f["token"] for f in ds.data_infos} == set(spec["samples"])
    # Ensure the temporal dataloader cannot silently interleave recordings.
    last = None
    seen = set()
    for row in ds.data_infos:
        if row["scene_token"] != last:
            last = row["scene_token"]
            assert last not in seen
            seen.add(last)
            previous = ""
        assert row["prev"] == previous
        previous = row["token"]
    return ds
