"""Blind APLAD v1 scoring. Model adapters supply aligned, paired predictions."""

import math
from itertools import groupby


def _number(value, *, nonnegative=False):
    if type(value) not in (int, float):
        raise ValueError("expected a number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("number out of range") from exc
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError("invalid numeric value")
    return value


def _array(values, minimum=1):
    if not isinstance(values, (list, tuple)) or len(values) < minimum:
        raise ValueError(f"expected an array with at least {minimum} elements")
    return values


def ade(predicted, recorded):
    """Mean XY distance on the same valid steps, in one coordinate system."""
    if len(_array(predicted)) != len(_array(recorded)):
        raise ValueError("the two trajectories must cover the same steps")

    def point(xy):
        if len(_array(xy)) != 2:
            raise ValueError("expected XY coordinates")
        return tuple(_number(x) for x in xy)

    return _number(math.fsum(math.dist(point(a), point(b)) / len(predicted)
                             for a, b in zip(predicted, recorded)))


def bald(samples):
    """Mutual information in nats for one aligned object/pixel, L draws × C classes."""
    draws = []
    for sample in _array(samples, 2):
        probs = [_number(p, nonnegative=True) for p in _array(sample, 2)]
        if draws and len(probs) != len(draws[0]):
            raise ValueError("inconsistent number of classes")
        if max(probs) > 1 or not math.isclose(math.fsum(probs), 1, abs_tol=1e-6):
            raise ValueError("class probabilities must sum to one")
        draws.append(probs)

    def entropy(probs):
        return -math.fsum(p * math.log(p) for p in probs if p)

    if all(draw == draws[0] for draw in draws[1:]):
        return 0.0
    mean = [math.fsum(column) / len(draws) for column in zip(*draws)]
    return max(0.0, entropy(mean) - math.fsum(map(entropy, draws)) / len(draws))


def aligned_uncertainty(task, samples):
    """Aggregate L × aligned sites × classes. D uses [absent, present]; M uses valid pixels.

    Reuse a fixed set of anchors and encode an unmatched detection as [1, 0].
    Empty detections are flagged; an empty map region is invalid.
    """
    if task not in ("D", "M"):
        raise ValueError("task must be D or M")
    sizes = {len(_array(draw, 0)) for draw in _array(samples, 2)}
    if len(sizes) != 1 or (task == "M" and 0 in sizes):
        raise ValueError("inconsistent anchors or missing valid map region")
    values = []
    for site in zip(*samples):
        if task == "D" and len(_array(site[0])) != 2:
            raise ValueError("D requires binary existence probabilities")
        values.append(bald(site))
    if task == "D":
        uncertainty = math.fsum(values) / len(values) if values else 0.0
    else:
        values.sort()
        # Linear interpolation at the 90th percentile.
        index = 0.9 * (len(values) - 1)
        lo = values[int(index)]
        uncertainty = lo + (index - int(index)) * (values[math.ceil(index)] - lo)
    return {"uncertainty": uncertainty, "empty_detection": not values}


def _percentiles(values):
    """One-based midranks over the whole pool, except zeros always score zero."""
    result = {}
    start = 0
    for value, group in groupby(sorted(values, key=values.get), key=values.get):
        keys = list(group)
        end = start + len(keys)
        rank = (start + 1 + end) / (2 * len(values)) if value else 0.0
        result.update(dict.fromkeys(keys, rank))
        start = end
    return result


def _summarize(task, row):
    required = {"uncertainty", "planning", "cognitive"}
    if not isinstance(row, dict) or set(row) - {"empty_detection"} != required:
        raise ValueError("expected uncertainty and paired planning/cognitive responses")
    empty = row.get("empty_detection", False)
    if type(empty) is not bool or (empty and task != "D"):
        raise ValueError("invalid empty_detection flag")
    result = {"uncertainty": _number(row["uncertainty"], nonnegative=True),
              "empty_detection": empty}
    for name in ("planning", "cognitive"):
        values = [_number(v) for v in _array(row[name])]
        n = len(values)
        scale = max(map(abs, values))
        result[name] = values
        result[name + "_rms"] = (scale * math.sqrt(math.fsum((x / scale) ** 2 for x in values) / n)
                                  if scale else 0.0)
        result[name + "_mean"] = math.fsum(x / n for x in values)
        result[name + "_negative_fraction"] = sum(x < 0 for x in values) / n
    if len(result["planning"]) != len(result["cognitive"]):
        raise ValueError("planning and cognitive responses must share the same hypotheses")
    if empty and (result["uncertainty"] or any(result["cognitive"])):
        raise ValueError("empty detections require zero uncertainty and cognitive responses")
    return result


def _combine(q, h, planning_rank, cognitive_rank):
    planning = planning_rank * (1 + q) / 2
    cognitive = cognitive_rank * (1 + h) / 2
    return {"h": h, "planning_rank": planning_rank, "cognitive_rank": cognitive_rank,
            "planning_score": planning, "cognitive_score": cognitive,
            "score": (planning + cognitive) / 2}


def score_pool(rows):
    """Score a whole round keyed by scene ID; never include revealed labels.

    Each row has ade plus D and M records. Responses are paired control minus
    treatment errors and uncertainties; RMS measures sensitivity, not benefit.
    """
    if not isinstance(rows, dict) or not rows:
        raise ValueError("expected a nonempty candidate pool")
    result = {}
    for scene, row in rows.items():
        if not isinstance(scene, str) or not scene.strip():
            raise ValueError("expected a nonempty scene ID")
        if not isinstance(row, dict) or set(row) != {"ade", "D", "M"}:
            raise ValueError(f"{scene}: expected only ade, D and M")
        try:
            result[scene] = {"ade": _number(row["ade"], nonnegative=True)}
            for task in ("D", "M"):
                result[scene][task] = _summarize(task, row[task])
        except ValueError as exc:
            raise ValueError(f"{scene}: {exc}") from exc

    q = _percentiles({s: r["ade"] for s, r in result.items()})
    planning = _percentiles({(s, k): r[k]["planning_rms"]
                             for s, r in result.items() for k in ("D", "M")})
    for task in ("D", "M"):
        h = _percentiles({s: r[task]["uncertainty"] for s, r in result.items()})
        cognitive = _percentiles({s: r[task]["cognitive_rms"] for s, r in result.items()})
        for scene, row in result.items():
            row["q"] = q[scene]
            row[task].update(_combine(q[scene], h[scene], planning[scene, task], cognitive[scene]))
    return result
