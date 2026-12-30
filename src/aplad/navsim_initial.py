"""APLAD v1.0 section 2.3: action coverage on a log-isolated, thinned D0 pool."""

import math


GROUPS = ("straight", "turn", "stop")
STOP_MPS = 0.5
TURN_RADIANS = math.radians(15.0)


def classify(speeds, headings):
    """Classify one consecutive ego window. Near-standstill takes precedence.

    Speeds are magnitudes in m/s; headings are radians. The cutoffs are
    pilot settings, not official NAVSIM or ActiveAD labels.
    """
    speeds, headings = tuple(speeds), tuple(headings)
    if not speeds or len(speeds) != len(headings):
        raise ValueError("Expected equally long, nonempty speed and heading series")
    if any(not math.isfinite(s) or s < 0 for s in speeds):
        raise ValueError("Expected finite nonnegative speeds")
    if not all(math.isfinite(h) for h in headings):
        raise ValueError("Expected finite headings")
    # Shortest signed increments handle a crossing at +/- pi without
    # accumulating jitter as absolute rotation.
    yaw = math.fsum(math.remainder(b - a, math.tau)
                    for a, b in zip(headings, headings[1:]))
    if min(speeds) <= STOP_MPS:
        group = "stop"
    elif abs(yaw) >= TURN_RADIANS:
        group = "turn"
    else:
        group = "straight"
    return group, math.fsum(speeds) / len(speeds)


def _quotas(groups, budget):
    """Give each present action one slot, then apportion by sqrt(original size)."""
    if type(budget) is not int or not len(groups) <= budget <= sum(map(len, groups.values())):
        raise ValueError("Budget must cover each nonempty group and fit the pool")
    counts = dict.fromkeys(groups, 1)
    left = budget - len(groups)
    while left:
        weights = {k: math.sqrt(len(v)) for k, v in groups.items() if counts[k] < len(v)}
        total = sum(weights.values())
        shares = {k: left * w / total for k, w in weights.items()}
        full = [k for k in shares if counts[k] + shares[k] >= len(groups[k])]
        if full:
            for k in full:
                left -= len(groups[k]) - counts[k]
                counts[k] = len(groups[k])
            continue
        # Largest remainders, ties in GROUPS order.
        for k, share in shares.items():
            counts[k] += math.floor(share)
            left -= math.floor(share)
        for k in sorted(shares, key=lambda k: shares[k] % 1, reverse=True)[:left]:
            counts[k] += 1
        break
    return counts


def select_initial(rows, budget):
    """Select original rows at speed-rank midpoints, without reading auxiliary labels."""
    groups = {k: [] for k in GROUPS}
    seen = set()
    for row in rows:
        key = row["log_name"], row["token"]
        if not all(isinstance(v, str) and v.strip() for v in key) or key in seen:
            raise ValueError("Expected unique nonempty (log_name, token) pairs")
        seen.add(key)
        if row["group"] not in groups or not math.isfinite(row["speed"]) or row["speed"] < 0:
            raise ValueError("Invalid action group or speed")
        groups[row["group"]].append(row)
    groups = {k: v for k, v in groups.items() if v}
    counts = _quotas(groups, budget)
    selected = []
    for k, items in groups.items():
        items.sort(key=lambda row: (row["speed"], row["log_name"], row["token"]))
        n = counts[k]
        selected.extend(items[(2 * j + 1) * len(items) // (2 * n)] for j in range(n))
    return selected
