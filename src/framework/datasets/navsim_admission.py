"""Build an exact, log-isolated NAVSIM input plan from audited metadata only."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


ROLES = ("cold_start", "calibration", "candidate", "diagnostic_update",
         "diagnostic_eval", "validation")


def _read(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _key(item):
    return item["log_name"], item["anchor_token"]


def verify_inputs(selected, actual):
    """Check the loader's unique dataset index before shuffling or sampler padding."""
    expected, observed = Counter(map(_key, selected)), Counter(map(_key, actual))
    if expected != observed or any(n != 1 for n in observed.values()):
        raise ValueError("Input mismatch: missing=%d extra_or_duplicate=%d" %
                         (sum((expected - observed).values()), sum((observed - expected).values())))


def admit(inventory_path, sensor_path, decode_path, policy):
    inventory, digest = _read(inventory_path)
    sensors, sensor_hash = _read(sensor_path)
    decoded, decode_hash = _read(decode_path)
    if (inventory["official_token_filter_applied"] is not True or inventory["non_overlap"]
            or inventory["official_stride"] != inventory["inventory_stride"]):
        raise ValueError("Expected the official navtrain token inventory")
    logs = {}
    owners = {}
    for entry in inventory["logs"]:
        name = entry["log_name"]
        if name in logs:
            raise ValueError("Duplicate log")
        logs[name] = []
        for anchor in entry["anchors"]:
            window = anchor["window_tokens"]
            history = inventory["official_history"]
            if (len(window) != history + inventory["official_future"]
                    or window[history - 1] != anchor["anchor_token"]):
                raise ValueError("Invalid anchor window")
            for token in window:
                if owners.setdefault(token, name) != name:
                    raise ValueError("Frame shared across logs")
            logs[name].append(dict(anchor, log_name=name))
    pool = [item for rows in logs.values() for item in rows]
    if not pool or len(pool) != inventory["anchor_count"]:
        raise ValueError("Invalid inventory count")
    if (sensors["source_inventory_sha"] != digest or decoded["inventory_sha"] != digest
            or not decoded["full_inventory_covered"] or sensors["failed"] or sensors["failed_count"]
            or decoded["failed_count"] or sensors["passed_count"] != len(pool)
            or decoded["passed_count"] != len(pool)
            or any(row["passed"] is not True for row in decoded["results"])):
        raise ValueError("Incomplete or mismatched sensor audits")
    verify_inputs(pool, sensors["passed"])
    verify_inputs(pool, decoded["results"])
    if set(policy) != {"seed", "roles"} or type(policy["seed"]) is not int:
        raise ValueError("Expected integer seed and roles")
    if set(policy["roles"]) != set(ROLES):
        raise ValueError("Specify all six roles")
    used, selected = set(), {}
    for role in ROLES:
        spec = policy["roles"][role]
        names, count = spec["logs"], spec["count"]
        if (set(spec) != {"logs", "count"} or not isinstance(names, list)
                or len(set(names)) != len(names) or used.intersection(names)
                or not set(names) <= logs.keys()):
            raise ValueError("Unknown, duplicate or shared log: " + role)
        used.update(names)
        rows = sorted((a for name in names for a in logs[name]), key=_key)
        if type(count) is not int or not 0 < count <= len(rows):
            raise ValueError("%s: requested %s, capacity %d" % (role, count, len(rows)))
        rng = random.Random("%d:%s" % (policy["seed"], role))
        selected[role] = sorted(rng.sample(rows, count), key=_key)
    return dict(status="input_plan_only_not_training_authorization", policy=policy,
                inventory_sha=digest, sensor_sha=sensor_hash, decode_sha=decode_hash,
                roles=selected, counts={k: len(v) for k, v in selected.items()},
                planning_count=len(selected["cold_start"]) + len(selected["candidate"]),
                unique_frames=len({t for rows in selected.values() for a in rows
                                   for t in a["window_tokens"]}))
