"""Allocate one auxiliary label at most per scene, with exact D and M quotas."""

import heapq
import math
import random


def _integer_scores(scores):
    # Finite floats have power-of-two denominators. Compare differences and
    # running sums in one exact unit, even for near ties or signed Oracle gains.
    ratios = {}
    unit = 1
    for scene, pair in scores.items():
        if not isinstance(scene, str) or not scene.strip():
            raise ValueError("Expected nonempty scene IDs")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected (D, M) scores for " + scene)
        if not all(type(v) is int or (type(v) is float and math.isfinite(v)) for v in pair):
            raise ValueError("Expected finite numeric scores for " + scene)
        d, m = (v.as_integer_ratio() for v in pair)
        unit = max(unit, d[1], m[1])
        ratios[scene] = (d, m)
    return {key: (d * (unit // dd), m * (unit // md))
            for key, ((d, dd), (m, md)) in ratios.items()}


def _prefix_best(values, count):
    """Sum of the best count scores at every prefix of length >= count."""
    heap = []
    total = 0
    sums = [0]
    for value in values:
        if len(heap) < count:
            heapq.heappush(heap, value)
            total += value
        else:
            total += value - heapq.heappushpop(heap, value)
        sums.append(total)
    return sums


def _joint(ids, scores, det, map_count):
    # Order by map advantage. Swapping a D before an M never hurts, so some
    # optimum has a cut with all M on the left and all D on the right. Unused
    # scenes may be on either side. Find the best feasible cut in O(n log n).
    ids.sort(key=lambda s: scores[s][1] - scores[s][0], reverse=True)
    n = len(ids)
    if n == det + map_count:
        return {scene: "M" if i < map_count else "D" for i, scene in enumerate(ids)}
    left = _prefix_best((scores[s][1] for s in ids), map_count)
    right = _prefix_best((scores[s][0] for s in reversed(ids)), det)
    cut = max(range(map_count, n - det + 1), key=lambda i: left[i] + right[n - i])
    maps = heapq.nlargest(map_count, ids[:cut], key=lambda s: scores[s][1])
    detections = heapq.nlargest(det, ids[cut:], key=lambda s: scores[s][0])
    return {**dict.fromkeys(maps, "M"), **dict.fromkeys(detections, "D")}


def allocate(scores, det, map_count, *, seed=0, mode="joint"):
    """Return {scene_id: 'D' or 'M'}; omitted scenes retain planning only.

    scores maps each ID to (detection, map). joint maximizes their assigned
    sum. In RR/RA/AR/AA the first letter selects scenes (random or highest
    max score), the second assigns tasks (random or optimal on that subset).
    """
    if not isinstance(scores, dict) or type(seed) is not int:
        raise ValueError("Expected a score dictionary and an integer seed")
    if mode not in ("joint", "RR", "RA", "AR", "AA"):
        raise ValueError("Unknown allocation mode")
    if not all(type(v) is int and v >= 0 for v in (det, map_count)) or det + map_count > len(scores):
        raise ValueError("D and M quotas must be nonnegative integers fitting the pool")

    scores = _integer_scores(scores)
    rng = random.Random(seed)
    ids = sorted(scores)
    rng.shuffle(ids)  # stable, seeded tie-breaking independent of input order
    budget = det + map_count
    if not budget:
        return {}
    if mode == "joint":
        return _joint(ids, scores, det, map_count)
    if mode[0] == "A" and budget < len(ids):
        ids.sort(key=lambda s: max(scores[s]), reverse=True)
    chosen = ids[:budget]
    if mode[1] == "A":
        return _joint(chosen, scores, det, map_count)
    rng.shuffle(chosen)
    return {scene: "M" if i < map_count else "D" for i, scene in enumerate(chosen)}
