"""Scene-level Ego-Diversity initialization from ActiveAD, Section 4.1."""

import math


ENVIRONMENTS = ("DS", "DR", "NS", "NR")
COMMANDS = ("L", "R", "O", "S")


def _nonnegative_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value >= 0 and (isinstance(value, int) or math.isfinite(value))


def _command(left, right, threshold):
    if left >= threshold and right >= threshold:
        return "O"
    if left > threshold:
        return "L"
    if right > threshold:
        return "R"
    return "S"


def _apportion(sizes, budget, gamma):
    """Allocate by size**gamma, with capacity limits and largest remainders."""
    counts = dict.fromkeys(sizes, 0)
    available = [key for key in sizes if sizes[key]]
    while budget:
        # Scale by the largest size so that even large powers stay finite.
        largest = max(sizes[key] for key in available)
        weights = {key: (sizes[key] / largest) ** gamma for key in available}
        total = sum(weights.values())
        quotas = {key: budget * weights[key] / total for key in available}
        full = [key for key in available if quotas[key] >= sizes[key]]
        if full:
            for key in full:
                counts[key] = sizes[key]
                budget -= sizes[key]
            available = [key for key in available if key not in full]
            continue

        for key in available:
            counts[key] = math.floor(quotas[key])
        remaining = budget - sum(counts[key] for key in available)
        # A stable sort resolves ties in the declared environment/command order.
        by_remainder = sorted(available, key=lambda key: quotas[key] - counts[key],
                              reverse=True)
        for key in by_remainder[:remaining]:
            counts[key] += 1
        break
    return counts


def select_initial(scenes, budget, gamma=0.5, command_threshold=4):
    """Select initial scene tokens and return pool and selection counts by stratum.

    The caller supplies eligible training scenes. Each scene has a scene_token
    and activead metadata (environment, left_count, right_count, mean_speed_mps).
    Within each command group, take one midpoint from each equal-width rank
    interval. For equal speeds the scene token breaks ties.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not _nonnegative_number(gamma):
        raise ValueError("gamma must be finite and nonnegative")
    if type(command_threshold) is not int or command_threshold < 1:
        raise ValueError("command_threshold must be a positive integer")
    groups = {env: {cmd: [] for cmd in COMMANDS} for env in ENVIRONMENTS}
    seen = set()
    for scene in scenes:
        if not isinstance(scene, dict):
            raise ValueError("Each scene must be a dictionary")
        token = scene.get("scene_token")
        if not isinstance(token, str) or not token.strip() or token in seen:
            raise ValueError("scene_token must be a unique nonempty string")
        seen.add(token)
        meta = scene.get("activead")
        if not isinstance(meta, dict):
            raise ValueError("Missing activead metadata for " + token)
        env = meta.get("environment")
        if env not in ENVIRONMENTS:
            raise ValueError("Invalid environment for " + token)
        left, right = meta.get("left_count"), meta.get("right_count")
        if any(type(n) is not int or n < 0 for n in (left, right)):
            raise ValueError("left_count and right_count must be nonnegative integers for " + token)
        speed = meta.get("mean_speed_mps")
        if not _nonnegative_number(speed):
            raise ValueError("mean_speed_mps must be finite and nonnegative for " + token)
        groups[env][_command(left, right, command_threshold)].append((speed, token))

    if budget > len(seen):
        raise ValueError("budget exceeds number of eligible scenes")
    sizes = {env: sum(map(len, leaves.values())) for env, leaves in groups.items()}
    env_counts = _apportion(sizes, budget, gamma)
    audit_envs = {}
    selected = []
    for env, leaves in groups.items():
        leaf_sizes = {cmd: len(items) for cmd, items in leaves.items()}
        leaf_counts = _apportion(leaf_sizes, env_counts[env], gamma)
        audit_leaves = {}
        for cmd, items in leaves.items():
            items.sort()
            size, count = len(items), leaf_counts[cmd]
            for j in range(count):
                rank = (2 * j + 1) * size // (2 * count)
                selected.append(items[rank][1])
            audit_leaves[cmd] = {"pool": size, "selected": count}
        audit_envs[env] = {"pool": sizes[env], "selected": env_counts[env],
                           "commands": audit_leaves}
    return selected, {"pool": len(seen), "selected": len(selected), "environments": audit_envs}
