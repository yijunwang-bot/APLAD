"""Import binary center variables written by the original CoreSet solver."""
import hashlib
import math
import re

from framework.strategies.round_inputs import scene_ids, validate_artifact


def _centers(solution, size):
    if not isinstance(solution, str) or not solution.strip():
        raise ValueError("Expected nonempty Gurobi solution_text")
    centers = set()
    seen = set()
    for line in solution.splitlines():
        content = line.partition("#")[0].strip()
        if not content:
            continue
        parts = content.split()
        name = parts[0]
        if name.startswith(("x_", "z_")):
            continue
        match = re.fullmatch(r"y_(0|[1-9][0-9]*)", name)
        if not match or len(parts) != 2:
            raise ValueError("Invalid CoreSet solution line: " + content)
        index = int(match.group(1))
        if index >= size or index in seen:
            raise ValueError("Out-of-range or repeated center variable: " + name)
        seen.add(index)
        value = float(parts[1])
        # Tolerate small integrality deviations in a text export from an MIP solver.
        if not math.isfinite(value) or min(abs(value), abs(value - 1.0)) > 1e-5:
            raise ValueError("Expected a binary center value for " + name)
        if value > 0.5:
            centers.add(index)
    if len(seen) != size:
        raise ValueError("Expected one y_i center variable per CoreSet feature row")
    return sorted(centers)


def coreset_solution_update(strategy, manifest, round_index, labeled, remaining, budget, seed, artifacts):
    if set(strategy) != {"name", "upstream_commit"} or strategy["name"] != "coreset_gurobi":
        raise ValueError("Expected a coreset_gurobi strategy with upstream_commit")
    if type(budget) is not int or not 0 <= budget <= len(remaining):
        raise ValueError("CoreSet new-scene budget must fit the remaining pool")
    provenance = validate_artifact(
        artifacts, manifest, round_index, labeled, {"solution_text", "row_scene_tokens", "aggregation", "upstream_commit"},
        source_types=("synthetic", "solver_output")
    )
    commit = artifacts["upstream_commit"]
    if (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or commit != strategy["upstream_commit"]):
        raise ValueError("CoreSet upstream_commit differs from configured solver")
    aggregation = artifacts["aggregation"]
    if not isinstance(aggregation, str) or not aggregation.strip():
        raise ValueError("Expected feature aggregation description for CoreSet")
    rows = artifacts["row_scene_tokens"]
    if scene_ids(rows, "row_scene_tokens") != labeled | remaining:
        raise ValueError("CoreSet feature rows must cover all eligible scenes")
    indices = _centers(artifacts["solution_text"], len(rows))
    center_ids = [rows[i] for i in indices]
    if not labeled.issubset(center_ids):
        raise ValueError("CoreSet solution dropped a previously labeled center")
    selected = [token for token in center_ids if token in remaining]
    if len(selected) != budget:
        raise ValueError("CoreSet solution center count differs from the new-scene budget")
    provenance.update(upstream_commit=commit, aggregation=aggregation, row_scene_tokens=rows,
                      solution_sha256=hashlib.sha256(artifacts["solution_text"].encode("utf-8")).hexdigest())
    return selected, {"solver": "gurobi_solution_import", "center_indices": indices,
                      "artifact_provenance": provenance}
