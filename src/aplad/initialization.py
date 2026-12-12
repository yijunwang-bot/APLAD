"""Cold-start policies shared by the single-stage CLI and experiment planner."""
from .datasets.nuscenes import training_pool
from .strategies.activead.ego_diversity import select_initial
from .strategies.activeft import activeft_initial
from .strategies.random_sampling import RandomSampling


def _random(scenes, budget, strategy, seed):
    if set(strategy) - {"name", "requires_model_artifacts", "exhaustion_policy"}:
        raise ValueError("Unknown parameter for the random initializer")
    ids = [scene["scene_token"] for scene in scenes]
    return RandomSampling().select(ids, [], budget, seed), {"seed": seed}


def _ego_diversity(scenes, budget, strategy, seed):
    if set(strategy) - {"name", "gamma", "command_threshold"}:
        raise ValueError("Unknown parameter for the Ego-Diversity initializer")
    selected, strata = select_initial(scenes, budget, strategy["gamma"], strategy["command_threshold"])
    return selected, {"strata": strata, "gamma": strategy["gamma"],
                      "command_threshold": strategy["command_threshold"]}


INITIALIZERS = {"random": _random, "activead_ego_diversity": _ego_diversity,
                "activeft": activeft_initial}


def initialize_round(manifest, strategy, budget, seed=0, artifacts=None):
    """Return round zero in the same format consumed by any update policy."""
    name = strategy["name"]
    if name not in INITIALIZERS:
        raise ValueError("Unknown cold-start strategy: " + str(name))
    if type(budget) is not int or budget < 1 or type(seed) is not int:
        raise ValueError("Expected a positive initial budget and an integer seed")
    pool = set(training_pool(manifest))
    eligible = [s for s in manifest["scenes"] if s["scene_token"] in pool]
    if budget > len(pool):
        raise ValueError("Initial budget exceeds the eligible training pool")
    if artifacts is None:
        selected, details = INITIALIZERS[name](eligible, budget, strategy, seed)
    else:
        if not isinstance(artifacts, dict) or artifacts.get("dataset_version") != manifest["version"]:
            raise ValueError("Cold-start artifacts must match the manifest dataset version")
        if name in ("random", "activead_ego_diversity"):
            raise ValueError(name + " does not consume cold-start artifacts")
        selected, details = INITIALIZERS[name](eligible, budget, strategy, seed, artifacts)
    chosen = set(selected)
    if len(chosen) != budget or len(selected) != budget or not chosen <= pool:
        raise ValueError("Cold-start strategy did not return the requested unique eligible scenes")
    return dict(round=0, dataset_version=manifest["version"], strategy=name,
                selected_ids=selected, labeled_ids=sorted(chosen),
                pool_ids=sorted(pool - chosen), status="planned_not_trained", **details)
