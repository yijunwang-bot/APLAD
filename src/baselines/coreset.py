"""Greedy k-center acquisition from scene-level feature vectors."""

import math

from framework.strategies.round_inputs import validate_artifact


def _validate_embeddings(embeddings, expected):
    if not isinstance(embeddings, dict) or set(embeddings) != expected:
        raise ValueError("scene_embeddings must cover exactly the labeled and remaining scenes")
    dimension = None
    for token, vector in embeddings.items():
        if not isinstance(vector, list) or not vector:
            raise ValueError("Expected a nonempty feature vector for " + token)
        if dimension is None:
            dimension = len(vector)
        if len(vector) != dimension:
            raise ValueError("Inconsistent feature dimension for " + token)
        try:
            finite = all(type(x) in (int, float) and math.isfinite(x) for x in vector)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("Expected finite numeric features for " + token)


def coreset_update(strategy, manifest, round_index, labeled, remaining, budget, seed, artifacts):
    """Add the scene farthest from its nearest center, then update all distances."""
    if (set(strategy) - {"name", "solver", "metric"} or strategy.get("name") != "coreset"
            or strategy.get("solver", "kcenter_greedy") != "kcenter_greedy"
            or strategy.get("metric", "euclidean") != "euclidean"):
        raise ValueError("CoreSet supports solver=kcenter_greedy and metric=euclidean")
    if type(budget) is not int or not 0 <= budget <= len(remaining):
        raise ValueError("CoreSet budget must fit the remaining pool")
    if budget and not labeled:
        raise ValueError("CoreSet updates require at least one previously labeled scene")
    provenance = validate_artifact(artifacts, manifest, round_index, labeled,
                                   {"scene_embeddings", "aggregation"})
    aggregation = artifacts["aggregation"]
    if not isinstance(aggregation, str) or not aggregation.strip():
        raise ValueError("aggregation must describe how the scene embeddings were prepared")
    features = artifacts["scene_embeddings"]
    _validate_embeddings(features, labeled | remaining)
    selected, trace = [], []
    if budget:
        # Insertion order breaks distance ties by scene token across all rounds.
        nearest = {s: min(math.dist(features[s], features[c]) for c in labeled)
                   for s in sorted(remaining)}
        for _ in range(budget):
            token = max(nearest, key=nearest.get)
            distance = nearest.pop(token)
            if not math.isfinite(distance):
                raise ValueError("Euclidean distance exceeds the supported numeric range")
            selected.append(token)
            trace.append({"scene_token": token, "distance_to_nearest_center": distance})
            for candidate, previous_distance in nearest.items():
                nearest[candidate] = min(previous_distance, math.dist(features[candidate], features[token]))

    return selected, {"solver": "kcenter_greedy", "metric": "euclidean",
                      "aggregation": aggregation, "selection_trace": trace,
                      "artifact_provenance": provenance}
