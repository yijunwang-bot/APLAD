"""Generate scene-selection plans without launching model processes."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path

from aplad import __version__
from .models import MODELS
from baselines.random_sampling import RandomSampling
from .initialization import initialize_round
from .datasets.nuscenes import training_pool


STRATEGIES = {"random": RandomSampling}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_plan(config, manifest):
    if manifest["version"] != config["dataset"]["version"]:
        raise ValueError("Manifest version differs from configured dataset version")
    pool = training_pool(manifest)
    al = config["active_learning"]
    needed = al["initial_budget"] + al["acquisition_rounds"] * al["budget_per_round"]
    if needed > len(pool):
        raise ValueError("Total scene budget exceeds eligible training pool")
    if config["strategy"]["name"] == "activead_ego_diversity":
        if al["acquisition_rounds"] or al["budget_per_round"]:
            raise ValueError("ActiveAD Ego-Diversity supports only initial selection (round 0)")
        return [initialize_round(manifest, config["strategy"], al["initial_budget"])]
    strategy = STRATEGIES[config["strategy"]["name"]]()
    labeled, rounds = [], []
    for index in range(al["acquisition_rounds"] + 1):
        budget = al["initial_budget"] if index == 0 else al["budget_per_round"]
        seed = config["seed"] + index
        selected = strategy.select(pool, labeled, budget, seed)
        labeled = sorted(labeled + selected)
        rounds.append(dict(round=index, seed=seed, selected_ids=selected,
                           labeled_ids=list(labeled), pool_ids=sorted(set(pool) - set(labeled)),
                           status="planned_not_trained"))
    return rounds


def save_plan(output, config, manifest, rounds):
    output = Path(output).resolve()
    # Only new directories: a second invocation cannot overwrite an experiment.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "resolved_config.json", config)
    write_json(output / "manifest_snapshot.json", manifest)
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    write_json(output / "provenance.json", dict(
        aplad_version=__version__, python=platform.python_version(),
        git_commit=result.stdout.strip() if result.returncode == 0 else None,
        manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        model_integration=MODELS[config["model"]["name"]]().requirements(),
        execution="plan_only_no_training"))
    for item in rounds:
        folder = output / ("round_%03d" % item["round"])
        folder.mkdir()
        write_json(folder / "selection.json", item)
    write_json(output / "summary.json", dict(status="planned_not_trained", rounds=len(rounds)))
