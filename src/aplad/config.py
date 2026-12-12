"""Resolve explicit JSON configuration components without external dependencies."""
import json
from pathlib import Path


def read_json(path):
    def unique_keys(pairs):
        record = {}
        for key, value in pairs:
            if key in record:
                raise ValueError("Duplicate JSON key %r in %s" % (key, path))
            record[key] = value
        return record

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def load_experiment(path):
    path = Path(path).resolve()
    experiment = read_json(path)
    resolved = dict(experiment)
    for key in ("model", "dataset", "strategy", "machine"):
        resolved[key] = read_json(path.parent / experiment[key])
    if resolved["model"]["name"] != "vad" or resolved["dataset"]["name"] != "nuscenes":
        raise ValueError("Only the VAD / nuScenes combination is registered in v0.1")
    strategy_name = resolved["strategy"]["name"]
    if strategy_name not in ("random", "activead_ego_diversity"):
        raise ValueError("Unknown strategy; register an implementation before use")
    if resolved["dataset"]["selection_unit"] != "scene":
        raise ValueError("v0.1 samples complete scenes to preserve temporal context")
    al = resolved["active_learning"]
    for key in ("initial_budget", "budget_per_round", "acquisition_rounds"):
        if type(al[key]) is not int or al[key] < 0:
            raise ValueError(key + " must be a nonnegative integer")
    if al["initial_budget"] == 0:
        raise ValueError("initial_budget must be positive")
    if strategy_name == "activead_ego_diversity":
        if al["acquisition_rounds"] or al["budget_per_round"]:
            raise ValueError("ActiveAD Ego-Diversity supports only initial selection (round 0)")
    else:
        if type(resolved["seed"]) is not int:
            raise ValueError("seed must be an integer")
        if resolved["training"]["initialization"] != "same_pretrained_checkpoint":
            raise ValueError("The random baseline plans retraining from one fixed checkpoint")
    resolved["config_source"] = str(path)
    return resolved
