"""Export the nuScenes training scene manifest used by ActiveAD initialization."""

import argparse
import json
import math
import pickle
import re
import sys
from collections import defaultdict
from numbers import Integral, Real
from pathlib import Path


VERSION = "v1.0-trainval"
NIGHT = re.compile(r"\bnight(?:time|fall)?\b", re.IGNORECASE)
RAIN = re.compile(r"\brain(?:y|ing|fall|storm|drops)?\b", re.IGNORECASE)


def _encode_legacy_bytes(value, encoding):
    # Protocol 2 represents NumPy's raw bytes as latin1-encoded text.
    if not isinstance(value, str) or encoding != "latin1":
        raise pickle.UnpicklingError("Expected a latin1 byte string")
    return value.encode("latin1")


class VadInfoUnpickler(pickle.Unpickler):
    """Load known VAD data files with a restricted set of NumPy globals."""

    def find_class(self, module, name):
        if (module, name) == ("_codecs", "encode"):
            return _encode_legacy_bytes
        if module in {"__builtin__", "builtins"} and name == "bytes":
            return bytes
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return super().find_class(module, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {
            "_reconstruct", "scalar"
        }:
            import numpy

            core = numpy._core if hasattr(numpy, "_core") else numpy.core
            return getattr(core.multiarray, name)
        raise pickle.UnpicklingError("Unsupported pickle global: {}.{}".format(module, name))


def _valid_future_steps(frame):
    mask = frame.get("gt_ego_fut_masks")
    if hasattr(mask, "tolist"):
        mask = mask.tolist()
    if (not isinstance(mask, (tuple, list)) or not mask
            or any(value not in (0, 1) for value in mask)):
        raise ValueError("Invalid VAD future-step mask in sample " + frame["token"])
    steps = int(sum(mask))
    if any(value != 1 for value in mask[:steps]):
        raise ValueError("Noncontiguous VAD future-step mask in sample " + frame["token"])
    return steps


def _scene_features(scene, frames):
    name = scene["name"]
    if len(frames) < 2 or len(frames) != scene["nbr_samples"]:
        raise ValueError("Incomplete sample count for {}".format(name))
    if any(isinstance(f["timestamp"], bool) or not isinstance(f["timestamp"], Integral)
           for f in frames):
        raise ValueError("Invalid timestamp in {}".format(name))
    frames = sorted(frames, key=lambda f: f["timestamp"])
    if (frames[0]["token"] != scene["first_sample_token"]
            or frames[-1]["token"] != scene["last_sample_token"]):
        raise ValueError("Invalid sample endpoints for {}".format(name))

    distance = 0.0
    last_position = None
    left_count = right_count = 0
    prediction_frames = {}
    for i, frame in enumerate(frames):
        if (frame["prev"] != (frames[i - 1]["token"] if i else "")
                or frame["next"] != (frames[i + 1]["token"] if i + 1 < len(frames) else "")):
            raise ValueError("Broken sample chain in {}".format(name))
        if i and frame["timestamp"] <= frames[i - 1]["timestamp"]:
            raise ValueError("Repeated or non-increasing timestamp in {}".format(name))

        position = frame["ego2global_translation"][:2]
        if len(position) != 2 or any(not isinstance(p, Real) or not math.isfinite(p)
                                     for p in position):
            raise ValueError("Invalid ego position in {}".format(name))
        if last_position is not None:
            distance += math.hypot(position[0] - last_position[0], position[1] - last_position[1])
        last_position = position

        command = tuple(frame["gt_ego_fut_cmd"])
        if command not in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            raise ValueError("Invalid VAD driving command in {}".format(name))
        right_count += int(command[0])
        left_count += int(command[1])
        valid_steps = _valid_future_steps(frame)
        if valid_steps:
            prediction_frames[frame["token"]] = valid_steps

    description = scene["description"]
    lighting = "N" if NIGHT.search(description) else "D"
    weather = "R" if RAIN.search(description) else "S"
    duration_s = (frames[-1]["timestamp"] - frames[0]["timestamp"]) / 1e6
    features = dict(environment=lighting + weather, left_count=left_count, right_count=right_count,
                    mean_speed_mps=distance / duration_s)
    return features, prediction_frames, [frame["token"] for frame in frames]


def build_manifest(scene_table, vad_data, official_train_names):
    if vad_data["metadata"]["version"] != VERSION:
        raise ValueError("Expected VAD infos for " + VERSION)
    train_names = set(official_train_names)
    if not train_names:
        raise ValueError("Empty official train split")
    train_scenes = {s["token"]: s for s in scene_table if s["name"] in train_names}
    if (len(train_scenes) != len(train_names)
            or {s["name"] for s in train_scenes.values()} != train_names):
        raise ValueError("scene.json does not match official train scene names")
    grouped = defaultdict(list)
    seen = set()
    for frame in vad_data["infos"]:
        token = frame["token"]
        if not isinstance(token, str) or not token or token in seen:
            raise ValueError("Invalid or duplicate VAD sample token")
        if frame["scene_token"] not in train_scenes:
            raise ValueError("VAD train infos include a scene outside the official train split")
        seen.add(token)
        grouped[frame["scene_token"]].append(frame)

    scenes = []
    for token, scene in sorted(train_scenes.items()):
        frames = grouped[token]
        features, prediction_frames, sample_tokens = _scene_features(scene, frames)
        scenes.append(dict(scene_token=token, scene_name=scene["name"], split="train",
                           annotation_status="available", num_frames=len(frames),
                           sample_tokens=sample_tokens, prediction_frames=prediction_frames, activead=features))
    return {
        "schema_version": 1, "dataset": "nuscenes", "version": VERSION, "scenes": scenes,
        "metadata": {
            "split_source": "nuscenes.utils.splits.create_splits_scenes()['train']",
            "num_scenes": len(scenes), "num_frames": len(seen),
            "num_prediction_frames": sum(len(s["prediction_frames"]) for s in scenes),
            "prediction_frames_source": "Each VAD sample token maps to the valid prefix length "
                                        "of gt_ego_fut_masks. Zero-step frames are excluded.",
            "environment_source": "Case-insensitive search in scene.json description. "
                                  "Nonmatches default to day and non-rain. This is a proxy.",
            "night_regex": NIGHT.pattern, "rain_regex": RAIN.pattern,
            "command_source": "Count all VAD gt_ego_fut_cmd keyframes, in (right, left, straight) order.",
            "speed_source": "Sum of successive planar ego2global_translation distances in meters "
                            "divided by elapsed sample.timestamp in seconds (raw microseconds).",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-table", required=True, type=Path, help="nuScenes v1.0-trainval/scene.json")
    parser.add_argument("--train-infos", required=True, type=Path, help="VAD train infos pickle")
    args = parser.parse_args()
    from nuscenes.utils.splits import create_splits_scenes

    with args.scene_table.open(encoding="utf-8") as source:
        scene_table = json.load(source)
    with args.train_infos.open("rb") as source:
        vad_data = VadInfoUnpickler(source).load()
    result = build_manifest(scene_table, vad_data, create_splits_scenes()["train"])
    result["metadata"].update(scene_table=args.scene_table.name, train_infos=args.train_infos.name)
    json.dump(result, sys.stdout, ensure_ascii=False, allow_nan=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
