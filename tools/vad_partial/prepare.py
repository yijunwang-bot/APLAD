"""Build all selectors and VAD labels from nuScenes raw data on this machine."""
import argparse
import hashlib
import importlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from pyquaternion import Quaternion

from tools.nuscenes.export_activead_manifest import build_manifest
from baselines.activead.ego_diversity import select_initial
from paths import PROJECT

DATA = Path("data/nuscenes")
OUT = Path("inputs")
VERSION = "v1.0-trainval"
SEED = 42


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    else:
        with tmp.open("wb") as dst:
            pickle.dump(obj, dst, protocol=4)
    tmp.replace(path)


def group_samples(nusc):
    result = defaultdict(list)
    for sample in nusc.sample:
        result[sample["scene_token"]].append(sample)
    for group in result.values():
        group.sort(key=lambda s: s["timestamp"])
    assert len(result) == 850 and len(nusc.sample) == 34149
    return result


def scene_inputs(nusc, rows):
    # Reconstruct VAD's 3s command from ground-truth ego poses for selection.
    poses = []
    for s in rows:
        sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        re = Quaternion(ep["rotation"]).rotation_matrix
        rc = Quaternion(cs["rotation"]).rotation_matrix
        position = re @ cs["translation"] + np.asarray(ep["translation"])
        poses.append((position, ep, cs, re, rc))
    for i, s in enumerate(rows):
        _, ep, cs, re, rc = poses[i]
        n = min(6, len(rows)-1-i)
        target = poses[i+n][0]
        x = (rc.T @ (re.T @ (target-ep["translation"])-cs["translation"]))[0]
        yield dict(token=s["token"], scene_token=s["scene_token"], timestamp=s["timestamp"],
                   prev=s["prev"], next=s["next"], ego2global_translation=ep["translation"],
                   gt_ego_fut_masks=[1]*n+[0]*(6-n),
                   gt_ego_fut_cmd=[int(x >= 2), int(x <= -2), int(-2 < x < 2)])


def select(nusc, grouped):
    names = create_splits_scenes()
    table = {s["token"]: s["name"] for s in nusc.scene}
    train, val = [sorted(s for s in table if table[s] in set(names[k])) for k in ("train", "val")]
    assert len(train) == 700 and len(val) == 150 and set(train).isdisjoint(val)
    pool = dict(metadata={"version": VERSION},
                infos=[r for s in train for r in scene_inputs(nusc, grouped[s])])
    manifest = build_manifest(nusc.scene, pool, names["train"])
    assert manifest["metadata"]["num_frames"] == 28130
    config = json.loads((PROJECT / "configs/strategies/activead_ego_diversity.json").read_text())
    m0, strata = select_initial(manifest["scenes"], 70, config["gamma"], config["command_threshold"])
    update = random.Random(SEED).sample(sorted(set(train)-set(m0)), 70)
    tasks = ["det", "map", "motion"]
    rng = random.Random(SEED)
    assignment = tasks*23 + [rng.choice(tasks)]
    rng.shuffle(assignment)
    labels = dict(zip(sorted(update), assignment))
    selections = dict(m0=m0, update=update, val=val)
    assert len(set(m0+update+val)) == 290
    stats = {}
    for key, selected in selections.items():
        records = {r["token"]: dict(scene=table[t], scene_token=t,
                                     random_task=labels.get(t, "full"))
                   for t in selected for r in grouped[t]}
        stats[key] = dict(scenes=len(selected), frames=len(records))
        write(OUT/(key+".json"), dict(seed=SEED, split=key, scenes=selected, samples=records))
    assert stats["val"]["frames"] == 6019
    write(OUT/"pool.json", manifest)
    write(OUT/"selection.json", dict(seed=SEED, counts=stats, m0=m0, update=update, val=val,
                                     random_tasks=labels, strata=strata, strategy=config))
    print(stats, Counter(assignment), flush=True)


class SceneView:
    def __init__(self, nusc, rows):
        self.nusc = nusc
        self.sample = rows

    def __getattr__(self, key):
        return getattr(self.nusc, key)

    def get_sample_data(self, token):
        # VAD discards camera boxes here. Do not project 3D boxes six times.
        sd = self.nusc.get("sample_data", token)
        if sd["sensor_modality"] == "camera":
            cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            return self.nusc.get_sample_data_path(token), [], np.array(cs["camera_intrinsic"])
        return self.nusc.get_sample_data(token)


class SceneBus(NuScenesCanBus):
    # The native converter re-reads and mutates pose dictionaries per frame.
    # Only cache within a scene, and give each call its own dictionaries.
    @lru_cache(maxsize=2)
    def _messages(self, name, kind):
        return super().get_messages(name, kind)

    def get_messages(self, name, kind):
        return [row.copy() for row in self._messages(name, kind)]


def convert_scene(token):
    scene = NUSC.get("scene", token)["name"]
    rows = GROUPED[token]
    path = OUT/"by_scene"/(scene+".pkl")
    if not path.exists():
        view = SceneView(NUSC, rows)
        train, val = CONVERTER._fill_trainval_infos(view, BUS, {token}, set(), max_sweeps=0)
        assert not val and len(train) == len(rows)
        missing = int(scene[-4:]) in BUS.can_blacklist
        for i, (expected, rec) in enumerate(zip(scene_inputs(NUSC, rows), train)):
            assert rec["frame_idx"] == i and rec["token"] == expected["token"]
            assert np.array_equal(expected["gt_ego_fut_cmd"], rec["gt_ego_fut_cmd"])
            assert np.array_equal(expected["gt_ego_fut_masks"], rec["gt_ego_fut_masks"])
            if not missing and not np.any(rec["can_bus"]):
                raise ValueError("Unexpected missing CAN state in " + scene)
            if not all(Path(cam["data_path"]).is_file() for cam in rec["cams"].values()):
                raise FileNotFoundError(scene)
        write(path, train)
    return token


def convert(nusc, grouped):
    global NUSC, GROUPED, BUS, CONVERTER
    NUSC, GROUPED = nusc, grouped
    assert Path("checks/can.json").is_file() and Path("checks/sensors.json").is_file()
    BUS = SceneBus(dataroot="data")
    # The upstream module parses argv on import; call its trainval function only.
    original = sys.argv
    try:
        sys.argv = ["convert", "nuscenes", "--out-dir", str(OUT)]
        CONVERTER = importlib.import_module("external.models.vad.tools.data_converter.vad_nuscenes_converter")
    finally:
        sys.argv = original
    CONVERTER.mmcv.track_iter_progress = lambda x: x
    mapping = {s["token"]: s["name"] for s in nusc.scene}
    absent = [name for name in mapping.values() if not Path("data/can_bus", name+"_pose.json").is_file()]
    assert all(int(name[-4:]) in BUS.can_blacklist for name in absent), absent
    for name in mapping.values():
        if name not in absent and not Path("data/can_bus", name+"_steeranglefeedback.json").is_file():
            raise ValueError("Missing steering: " + name)
    absent = sorted(name for name in mapping.values() if int(name[-4:]) in BUS.can_blacklist)
    print("No CAN (devkit exceptions):", absent, flush=True)
    (OUT/"by_scene").mkdir(exist_ok=True)
    for split in ("m0", "update", "val"):
        spec = json.loads((OUT/(split+".json")).read_text())
        with mp.get_context("fork").Pool(5) as workers:
            for i, _ in enumerate(workers.imap_unordered(convert_scene, spec["scenes"])):
                print(split, i+1, "/", len(spec["scenes"]), flush=True)
        frames = []
        for token in spec["scenes"]:
            with (OUT/"by_scene"/(mapping[token]+".pkl")).open("rb") as f:
                frames.extend(pickle.load(f))
        assert len(frames) == len(spec["samples"]) and set(spec["samples"]) == {r["token"] for r in frames}
        assert sum(int(r["fut_valid_flag"]) for r in frames) == len(frames)-6*len(spec["scenes"])
        for r in frames:
            if r["gt_velocity"].size == 0:
                r["gt_velocity"] = r["gt_velocity"].reshape(0, 2)
        dest = OUT/split
        dest.mkdir(exist_ok=True)
        write(dest/"train.pkl", dict(metadata={"version": VERSION}, infos=frames))
        write(dest/"audit.json", dict(count=len(frames),
              sha256=hashlib.sha256((dest/"train.pkl").read_bytes()).hexdigest(),
              no_can=[mapping[t] for t in spec["scenes"] if mapping[t] in absent],
              valid=sum(int(r["fut_valid_flag"]) for r in frames)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "convert"))
    args = parser.parse_args()
    dataset = NuScenes(version=VERSION, dataroot=str(DATA), verbose=True)
    groups = group_samples(dataset)
    if args.stage == "select":
        select(dataset, groups)
    else:
        convert(dataset, groups)
