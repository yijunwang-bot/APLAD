"""Score one unlabeled candidate pool using ActiveAD equations (3) through (6)."""

import math


METRICS = ("de", "sc", "au")


def _number(value, name, minimum=None, maximum=None):
    if type(value) not in (int, float):
        raise ValueError(name + " must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(name + " is outside the supported numeric range") from exc
    if not math.isfinite(value):
        raise ValueError(name + " must be finite")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(name + " is outside the allowed range")
    return value


def _point(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(name + " must be an [x, y] point in metres")
    return _number(value[0], name), _number(value[1], name)


def _trajectory(value, name, steps=None):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(name + " must contain at least one valid forecast step")
    if steps is not None and len(value) != steps:
        raise ValueError(name + " must align with ego_prediction at every step")
    return [_point(point, name) for point in value]


def _fields(record, expected, name):
    if not isinstance(record, dict) or record.keys() != set(expected):
        raise ValueError(name + " must contain exactly " + ", ".join(expected))


def _entropy(probabilities):
    if not isinstance(probabilities, (list, tuple)) or not probabilities:
        raise ValueError("mode_probabilities must contain the probabilities of the predicted modes")
    probs = [_number(p, "mode_probabilities", 0, 1) for p in probabilities]
    if not math.isclose(math.fsum(probs), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("mode_probabilities must sum to one")
    return -math.fsum(p * math.log(p) for p in probs if p > 0)


def _score_frame(frame, confidence_threshold, distance_threshold_m):
    _fields(frame, ("ego_prediction", "ego_recorded", "agents"), "frame")
    ego = _trajectory(frame["ego_prediction"], "ego_prediction")
    recorded = _trajectory(frame["ego_recorded"], "ego_recorded", len(ego))
    de = math.fsum(math.dist(p, r) / len(ego) for p, r in zip(ego, recorded))
    agents = frame["agents"]
    if not isinstance(agents, (list, tuple)):
        raise ValueError("agents must be an array of predicted agents")
    closest = [math.inf] * len(ego)
    uncertainties = []
    for agent in agents:
        _fields(agent, ("confidence", "current_position", "trajectory", "mode_probabilities"),
                "predicted agent")
        confidence = _number(agent["confidence"], "confidence", 0, 1)
        position = _point(agent["current_position"], "current_position")
        trajectory = _trajectory(agent["trajectory"], "trajectory", len(ego))
        entropy = _entropy(agent["mode_probabilities"])
        if confidence >= confidence_threshold:
            for t, (pred, other) in enumerate(zip(ego, trajectory)):
                closest[t] = min(closest[t], math.dist(pred, other))
        distance = math.hypot(*position)
        if distance <= distance_threshold_m and entropy > 0:
            uncertainties.append(math.exp(distance_threshold_m - distance) * entropy)
    sc = math.fsum(math.exp(-distance) for distance in closest)
    return {"de": de, "sc": sc, "au": math.fsum(uncertainties)}


def rank_scenes(predictions, alpha=1.0, beta=1.0, confidence_threshold=0.5,
                distance_threshold_m=3.0):
    """Rank scene_token -> frames for one round, normalizing over this pool.

    Positions are absolute XY points in the current ego frame in metres, with
    the current ego at (0, 0). All trajectories in a frame cover the same valid
    future steps. ego_recorded is logged odometry. Agent positions, chosen
    trajectories and mode probabilities come from inference. Detection
    confidence gates SC, while current ego distance gates AU.

    Frame scores are averaged per scene (a reproduction convention). A constant
    metric column normalizes to zero. Equal scores are ordered by scene token.
    """
    alpha = _number(alpha, "alpha", 0)
    beta = _number(beta, "beta", 0)
    confidence_threshold = _number(confidence_threshold, "confidence_threshold", 0, 1)
    distance_threshold_m = _number(distance_threshold_m, "distance_threshold_m", 0)
    if not isinstance(predictions, dict):
        raise ValueError("predictions must map scene tokens to arrays of frames")
    ranked = []
    for token, frames in predictions.items():
        if not isinstance(token, str) or not token.strip():
            raise ValueError("scene_token must be a nonempty string")
        if not isinstance(frames, (list, tuple)) or not frames:
            raise ValueError("No valid frames for scene " + token)
        frame_scores = []
        for i, frame in enumerate(frames):
            try:
                scores = _score_frame(frame, confidence_threshold, distance_threshold_m)
                for key, value in scores.items():
                    _number(value, key)
            except (ValueError, OverflowError) as exc:
                raise ValueError("scene %s frame %d: %s" % (token, i, exc)) from exc
            frame_scores.append(scores)
        raw = {key: math.fsum(s[key] / len(frames) for s in frame_scores) for key in METRICS}
        ranked.append({"scene_token": token, "raw": raw, "normalized": {}})

    if not ranked:
        return ranked
    for key in METRICS:
        values = [row["raw"][key] for row in ranked]
        low, high = min(values), max(values)
        for row in ranked:
            row["normalized"][key] = (row["raw"][key] - low) / (high - low) if high > low else 0.0
    for row in ranked:
        norm = row["normalized"]
        row["score"] = _number(norm["de"] + alpha * norm["sc"] + beta * norm["au"], "score")
    return sorted(ranked, key=lambda row: (-row["score"], row["scene_token"]))
