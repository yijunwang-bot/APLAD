"""Apply one update strategy to a completed selection from any initializer."""

from .datasets.nuscenes import training_pool
from .strategies.activead.incremental import rank_scenes
from .strategies.random_sampling import RandomSampling


def _ids(value, field):
    if not isinstance(value, list) or any(not isinstance(i, str) or not i.strip() for i in value):
        raise ValueError("{} must be a JSON array of nonempty scene IDs".format(field))
    ids = set(value)
    if len(ids) != len(value):
        raise ValueError("{} contains duplicate scene IDs".format(field))
    return ids


def _check_options(strategy, allowed):
    unknown = set(strategy) - allowed
    if unknown:
        raise ValueError("Unknown {} strategy options: {}".format(strategy["name"], ", ".join(sorted(unknown))))


def _random_update(strategy, manifest, round_index, labeled, remaining, budget, seed, artifacts):
    _check_options(strategy, {"name", "requires_model_artifacts", "exhaustion_policy"})
    if strategy.get("requires_model_artifacts", False) is not False or strategy.get("exhaustion_policy", "error") != "error":
        raise ValueError("Random updates use requires_model_artifacts=false and exhaustion_policy=error")
    if artifacts is not None:
        raise ValueError("Random updates take no prediction artifacts")
    round_seed = seed + round_index
    selected = RandomSampling().select(remaining, labeled, budget, round_seed)
    return selected, {"seed": round_seed}


def _model_frames(manifest, predictions):
    """Validate all candidate frames against the manifest before computing any scores."""
    clean = {}
    indexed = {s["scene_token"]: s["prediction_frames"] for s in manifest["scenes"] if "prediction_frames" in s}
    if not indexed:
        raise ValueError("Model predictions require a manifest with prediction_frames")
    for scene, frames in predictions.items():
        expected = indexed.get(scene)
        if (not isinstance(expected, dict) or not expected
                or any(not isinstance(k, str) or not k.strip() or type(n) is not int or n < 1
                       for k, n in expected.items())):
            raise ValueError("Invalid or missing manifest prediction_frames for scene " + scene)
        if not isinstance(frames, list):
            raise ValueError("Model frames must be an array for scene " + scene)
        seen = set()
        clean[scene] = []
        for frame in frames:
            token = frame.get("sample_token") if isinstance(frame, dict) else None
            if not isinstance(token, str) or token not in expected or token in seen:
                raise ValueError("Unknown, missing or duplicate sample_token in scene {}: {}".format(scene, token))
            trajectory = frame.get("ego_prediction")
            if not isinstance(trajectory, list) or len(trajectory) != expected[token]:
                raise ValueError("Forecast length differs from manifest for scene {}, sample {}".format(scene, token))
            seen.add(token)
            clean[scene].append({k: v for k, v in frame.items() if k != "sample_token"})
        if seen != set(expected):
            raise ValueError("Incomplete frame coverage for scene {} (missing {})".format(scene, len(expected) - len(seen)))
    return clean


def _activead_update(strategy, manifest, round_index, labeled, remaining, budget, seed, artifacts):
    _check_options(strategy, {"name", "requires_model_artifacts", "alpha", "beta", "confidence_threshold",
                              "distance_threshold_m"})
    if strategy.get("requires_model_artifacts", True) is not True:
        raise ValueError("ActiveAD incremental updates require prediction artifacts")
    required = {"schema_version", "dataset_version", "round", "labeled_ids", "checkpoint_id",
                "source_type", "predictions"}
    if not isinstance(artifacts, dict) or set(artifacts) != required:
        raise ValueError("ActiveAD artifacts must contain exactly: " + ", ".join(sorted(required)))
    if type(artifacts["schema_version"]) is not int or artifacts["schema_version"] != 1:
        raise ValueError("Unsupported prediction artifact schema_version (expected 1)")
    if artifacts["dataset_version"] != manifest["version"]:
        raise ValueError("Prediction artifacts do not match the manifest dataset version")
    if type(artifacts["round"]) is not int or artifacts["round"] != round_index:
        raise ValueError("Prediction artifacts belong to a different round")
    if _ids(artifacts["labeled_ids"], "artifact labeled_ids") != labeled:
        raise ValueError("Prediction artifacts do not match the previous labeled_ids")
    if not isinstance(artifacts["checkpoint_id"], str) or not artifacts["checkpoint_id"].strip():
        raise ValueError("Prediction artifacts require a nonempty checkpoint_id")
    if artifacts["source_type"] not in ("synthetic", "model_inference"):
        raise ValueError("Prediction source_type must be synthetic or model_inference")
    predictions = artifacts["predictions"]
    if not isinstance(predictions, dict) or set(predictions) != remaining:
        raise ValueError("Predictions must cover exactly the remaining scene pool")
    if artifacts["source_type"] == "model_inference":
        predictions = _model_frames(manifest, predictions)

    parameters = {
        "alpha": strategy.get("alpha", 1.0),
        "beta": strategy.get("beta", 1.0),
        "confidence_threshold": strategy.get("confidence_threshold", 0.5),
        "distance_threshold_m": strategy.get("distance_threshold_m", 3.0),
    }
    ranking = rank_scenes(predictions, **parameters)
    selected = [row["scene_token"] for row in ranking[:budget]]
    provenance = {key: artifacts[key] for key in sorted(required - {"predictions", "labeled_ids"})}
    provenance["labeled_ids"] = sorted(labeled)
    return selected, dict(artifact_provenance=provenance, scoring_parameters=parameters, ranking=ranking)


UPDATE_STRATEGIES = {"random": _random_update, "activead_incremental": _activead_update}


def advance_round(manifest, previous, strategy, budget, artifacts=None, seed=0):
    """Select from the previous remainder, preserving the cumulative train split."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(previous, dict) or type(previous.get("round")) is not int or previous["round"] < 0:
        raise ValueError("Previous selection requires a nonnegative integer round")
    dataset_version = manifest["version"]
    if "dataset_version" in previous and previous["dataset_version"] != dataset_version:
        raise ValueError("Previous selection belongs to a different dataset version")
    labeled = _ids(previous.get("labeled_ids"), "previous labeled_ids")
    remaining = _ids(previous.get("pool_ids"), "previous pool_ids")
    eligible = _ids(training_pool(manifest), "eligible manifest IDs")
    if labeled.intersection(remaining) or labeled.union(remaining) != eligible:
        raise ValueError("Previous labeled_ids and pool_ids must partition the eligible training pool")
    if budget > len(remaining):
        raise ValueError("Requested budget exceeds remaining pool")
    name = strategy.get("name") if isinstance(strategy, dict) else None
    if not isinstance(name, str) or name not in UPDATE_STRATEGIES:
        raise ValueError("Unsupported update strategy: {}".format(name))

    round_index = previous["round"] + 1
    selected, details = UPDATE_STRATEGIES[name](strategy, manifest, round_index, labeled,
                                                remaining, budget, seed, artifacts)
    selected_set = _ids(selected, "strategy selected_ids")
    if len(selected_set) != budget or not selected_set.issubset(remaining):
        raise ValueError("Update strategy must select exactly the budget from the remaining pool")
    return dict(
        round=round_index, strategy=name, dataset_version=dataset_version, selected_ids=selected,
        labeled_ids=sorted(labeled | selected_set), pool_ids=sorted(remaining - selected_set),
        status="planned_not_trained", **details
    )
