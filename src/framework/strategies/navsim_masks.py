"""Scene-level auxiliary label permissions. Every row retains planning GT."""

import random
from collections import Counter


def _keys(rows):
    keys = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected scene dictionaries")
        pair = row.get("log_name"), row.get("token")
        if not all(isinstance(x, str) and x.strip() for x in pair):
            raise ValueError("Expected nonempty log_name and token")
        keys.append(pair)
    if not keys or len(keys) % 2 or len(set(keys)) != len(keys):
        raise ValueError("Need a positive even number of distinct (log_name, token) pairs")
    return keys


def check_masks(rows, masks):
    """Raise ValueError if any of the six arms violates its exact label budget."""
    n = len(_keys(rows))
    quotas = {
        "P": {"P": n}, "D": {"D": n}, "M": {"M": n},
        "R": {"D": n // 2, "M": n // 2},
        "H": {"P": n // 2, "DM": n // 2}, "F": {"DM": n},
    }
    if not isinstance(masks, dict) or set(masks) != set(quotas):
        raise ValueError("Expected exactly P, D, M, R, H, F")
    for arm, expected in quotas.items():
        labels = masks[arm]
        if (not isinstance(labels, list) or len(labels) != n
                or not all(isinstance(label, str) for label in labels)
                or dict(Counter(labels)) != expected):
            raise ValueError(f"Invalid permissions for {arm}: expected {expected}")


def make_masks(rows, seed=42):
    """Return masks in input order with randomization keyed by scene, not row position."""
    keys = _keys(rows)
    n = len(keys)
    population = sorted(keys)
    # Independent streams avoid accidentally making H coincide with R's detection subset.
    det = set(random.Random(f"{seed}:R").sample(population, n // 2))
    full = set(random.Random(f"{seed}:H").sample(population, n // 2))
    return {
        "P": ["P"] * n, "D": ["D"] * n, "M": ["M"] * n,
        "R": ["D" if k in det else "M" for k in keys],
        "H": ["DM" if k in full else "P" for k in keys],
        "F": ["DM"] * n,
    }
