"""Map official ActiveFT feature-row indices into the eligible scene pool."""
import re


def activeft_initial(scenes, budget, strategy, seed, artifacts=None):
    if set(strategy) != {"name", "upstream_commit"}:
        raise ValueError("ActiveFT requires name and upstream_commit in the strategy")
    fields = {"schema_version", "dataset_version", "source_type", "upstream_commit", "seed",
              "feature_id", "feature_sha256", "budget", "row_scene_tokens", "selected_indices"}
    if not isinstance(artifacts, dict) or set(artifacts) != fields:
        raise ValueError("Expected ActiveFT selection artifact with fields: " + ", ".join(sorted(fields)))
    if type(artifacts["schema_version"]) is not int or artifacts["schema_version"] != 1:
        raise ValueError("Unsupported ActiveFT schema_version")
    for key in ("feature_id", "dataset_version"):
        if not isinstance(artifacts[key], str) or not artifacts[key].strip():
            raise ValueError("Missing ActiveFT " + key)
    if artifacts["source_type"] not in ("official_selection", "synthetic"):
        raise ValueError("Invalid ActiveFT source_type")
    commit = artifacts["upstream_commit"]
    if (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or commit != strategy["upstream_commit"]):
        raise ValueError("ActiveFT upstream_commit does not match the pinned strategy")
    digest = artifacts["feature_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Expected a feature_sha256 for ActiveFT")
    if type(artifacts["seed"]) is not int or artifacts["seed"] != seed:
        raise ValueError("ActiveFT selection seed mismatch")
    if type(artifacts["budget"]) is not int or artifacts["budget"] != budget:
        raise ValueError("ActiveFT selection budget mismatch")
    tokens = sorted(s["scene_token"] for s in scenes)
    if artifacts["row_scene_tokens"] != tokens:
        raise ValueError("ActiveFT feature rows must match all eligible scene tokens in sorted order")
    indices = artifacts["selected_indices"]
    if (not isinstance(indices, list) or len(indices) != budget
            or any(type(i) is not int or i < 0 or i >= len(tokens) for i in indices)
            or len(set(indices)) != budget):
        raise ValueError("Invalid ActiveFT selected_indices for this pool and budget")
    provenance = {key: artifacts[key] for key in sorted(fields - {"row_scene_tokens"})}
    return [tokens[i] for i in indices], {"artifact_provenance": provenance}
