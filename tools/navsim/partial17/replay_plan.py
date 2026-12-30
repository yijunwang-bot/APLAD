"""Audit D02 and create an immutable cumulative plan without reading sensor labels."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def drive(log):
    name, start, end = log.rsplit("_", 2)
    if not (name and start.isdigit() and end.isdigit()):
        raise ValueError(log)
    return name


def make_plan(blocks, val_logs):
    """Keep complete held-out drives absent from the anchor and every update."""
    anchor_drives = {drive(log) for log, _ in blocks[0]}
    all_logs = {log for block in blocks for log, _ in block}
    reserved = {drive(log) for log in val_logs & all_logs} - anchor_drives
    seen, train, val, sizes = set(), [], [], []
    for i, block in enumerate(blocks):
        start = len(train)
        for log, token in block:
            if token in seen or "/" in log or not token.isalnum():
                raise ValueError("duplicate or invalid entry: " + token)
            seen.add(token)
            row = [log, token, i]
            if drive(log) in reserved:
                val.append(row)
            else:
                train.append(row)
        if len(train) == start:
            raise ValueError(f"empty incremental batch {i}")
        sizes.append(len(train))
    if not reserved or not val or sizes[0] != len(blocks[0]):
        raise ValueError("invalid validation split")
    if any(log not in val_logs for log, _, _ in val):
        raise ValueError("mixed train/val logs within one reserved drive")
    return dict(train=train, val=val, sizes=sizes, val_drives=sorted(reserved),
                anchor_default_val=sum(log in val_logs for log, _ in blocks[0]))


def order_for(count, seed, iteration):
    ids = list(range(count))
    random.Random(seed + iteration).shuffle(ids)
    return ids


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    for key in ("bootstrap", "shards", "split", "cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    import yaml
    val = set(yaml.safe_load(args.split.read_text())["val_logs"])
    files = [args.bootstrap] + [args.shards / f"shard_{j:03d}.json" for j in range(4, 21)]
    blocks = []
    for path in files:
        data = json.loads(path.read_text())
        block = [(t["log_name"], t["token"]) for t in data["tokens"]]
        if len(block) != data["token_count"]:
            raise ValueError(path)
        blocks.append(block)
    if list(map(len, blocks)) != [20000] + [5000] * 16 + [3288]:
        raise ValueError("not the D02 schedule")
    plan = make_plan(blocks, val)
    plan["sources"] = {str(p): digest(p) for p in files + [args.split]}
    plan["cache"] = str(args.cache.resolve(strict=True))
    for log, token, _ in plan["train"] + plan["val"]:
        for which in ("feature", "target"):
            item = args.cache / log / token / f"transfuser_{which}.gz"
            if item.stat().st_size <= 0:
                raise ValueError(item)
    with args.out.open("x") as out:
        json.dump(plan, out, separators=(",", ":"))
    print("plan", digest(args.out), plan["sizes"], len(plan["val"]), len(plan["val_drives"]))


if __name__ == "__main__":
    main()
