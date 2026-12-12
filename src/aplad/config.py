"""Resolve explicit JSON configuration components without external dependencies."""
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_experiment(path):
    path = Path(path).resolve()
    experiment = read_json(path)
    resolved = dict(experiment)
    for key in ("model", "dataset", "strategy", "machine"):
        resolved[key] = read_json(path.parent / experiment[key])
    if resolved["model"]["name"] != "vad" or resolved["dataset"]["name"] != "nuscenes":
        raise ValueError("Only the VAD / nuScenes combination is registered in v0.1")
    if resolved["strategy"]["name"] != "random":
        raise ValueError("Unknown strategy; register an implementation before use")
    if resolved["dataset"]["selection_unit"] != "scene":
        raise ValueError("v0.1 samples complete scenes to preserve temporal context")
    al = resolved["active_learning"]
    for key in ("initial_budget", "budget_per_round", "acquisition_rounds"):
        if type(al[key]) is not int or al[key] < 0:
            raise ValueError(key + " must be a nonnegative integer")
    if al["initial_budget"] == 0:
        raise ValueError("initial_budget must be positive")
    if type(resolved["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if resolved["training"]["initialization"] != "same_pretrained_checkpoint":
        raise ValueError("v0.1 plans independent retraining from one fixed checkpoint")
    resolved["config_source"] = str(path)
    return resolved
