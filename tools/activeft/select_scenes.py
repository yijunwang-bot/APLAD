"""Run the pinned ActiveFT full-pool selector on one embedding per scene."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from framework.config import read_json
from framework.datasets.nuscenes import load_manifest, training_pool
from baselines.activeft import activeft_initial


ROOT = Path(__file__).resolve().parents[2]
COMMIT = "0687b0090147e26eed36b29c87d3e0028156db47"
SOURCE_FILES = {
    "ActiveFT_CIFAR.py": "9d103593b700871b2dc520609b3963ed5e244065c98b92e587dd49355a0e7fc7",
    "utils.py": "dd6ed95c1299a2a6d2506bd39997fa2e0e7cd0acf1b1ef10be0d323264a15148",
}


def official_select(rows, budget, seed):
    """Invoke upstream optimize_dist with the defaults from its CIFAR entry point."""
    scripts = ROOT / "external/baselines/activeft/data_selection/sample_tools"
    for filename, expected in SOURCE_FILES.items():
        content = (scripts / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("ActiveFT source differs from pinned version: " + filename)
    sys.path.insert(0, str(scripts))
    try:
        from ActiveFT_CIFAR import optimize_dist
    finally:
        sys.path.pop(0)
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise ValueError("The upstream ActiveFT optimizer requires CUDA")
    random.seed(seed)
    torch.manual_seed(seed % (2**63))
    features = torch.tensor(rows, dtype=torch.float32, device="cuda")
    norms = features.norm(dim=1)
    if not bool(torch.isfinite(norms).all()) or bool((norms == 0).any()):
        raise ValueError("ActiveFT feature vectors must have finite, nonzero float32 norms")
    args = SimpleNamespace(temperature=0.07, init="random", distance="euclidean", balance=1.0,
                           lr=0.001, scheduler="none", max_iter=300)
    return sorted(optimize_dist(F.normalize(features, dim=1), budget, args))


def select(manifest, features, budget, seed):
    tokens = training_pool(manifest)
    if type(budget) is not int or not 1 <= budget <= len(tokens):
        raise ValueError("Budget must be between one and the eligible scene count")
    if (not isinstance(features, dict)
            or set(features) != {"schema_version", "dataset_version", "feature_id", "scene_features"}
            or type(features["schema_version"]) is not int or features["schema_version"] != 1):
        raise ValueError("Expected ActiveFT scene features schema_version 1")
    if features["dataset_version"] != manifest["version"]:
        raise ValueError("Feature dataset_version differs from the manifest")
    if not isinstance(features["feature_id"], str) or not features["feature_id"].strip():
        raise ValueError("Missing feature_id")
    vectors = features["scene_features"]
    if not isinstance(vectors, dict) or set(vectors) != set(tokens):
        raise ValueError("Expected one feature vector for every eligible training scene")
    rows = [vectors[token] for token in tokens]
    dim = None
    for token, row in zip(tokens, rows):
        if not isinstance(row, list) or not row or (dim is not None and len(row) != dim):
            raise ValueError("Invalid feature dimension for scene " + token)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in row) or not any(row):
            raise ValueError("Expected finite nonzero scene features for " + token)
        dim = len(row)
    fingerprint = json.dumps([tokens, rows], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    indices = official_select(rows, budget, seed)
    artifact = dict(schema_version=1, dataset_version=manifest["version"], source_type="official_selection",
                    upstream_commit=COMMIT, seed=seed, feature_id=features["feature_id"],
                    feature_sha256=hashlib.sha256(fingerprint.encode("utf-8")).hexdigest(),
                    budget=budget, row_scene_tokens=tokens, selected_indices=indices)
    activeft_initial([{"scene_token": t} for t in tokens], budget, {"name": "activeft", "upstream_commit": COMMIT},
                     seed, artifact)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--features", required=True, help="JSON of scene tokens and fixed-dimensional vectors")
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output already exists: " + str(args.output))
        artifact = select(load_manifest(args.manifest), read_json(args.features), args.budget, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as dest:
            dest.write(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n")
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
