"""Materialize the same full train set for all 17 epochs of the D02 runner."""
import argparse
import json
from pathlib import Path

from replay_plan import digest, drive, order_for


def fixed_plan(source):
    train, val = source["train"], source["val"]
    n, n0 = len(train), source["sizes"][0]
    if not 0 < n0 < n or not val:
        raise ValueError("empty anchor, training pool or validation")
    if any((i < n0) != (block == 0) for i, (_, _, block) in enumerate(train)):
        raise ValueError("incorrect original label pool")
    if len({x[1] for x in train + val}) != n + len(val):
        raise ValueError("duplicate token")
    if {drive(x[0]) for x in train} & {drive(x[0]) for x in val}:
        raise ValueError("shared training and validation drive")
    # Index 0 describes the already-trained anchor only. There is no epoch 0 update.
    return dict(source, protocol="fixed_full", epochs=17, sizes=[n0] + [n] * 17,
                source_shard_ends=source["sizes"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    src = json.loads(args.source.read_text())
    plan = fixed_plan(src)
    plan["source_sha256"] = digest(args.source)
    ordered = list(range(len(src["train"])))
    for epoch, size in enumerate(plan["sizes"][1:], 1):
        if sorted(order_for(size, 42, epoch)) != ordered:
            raise ValueError("incomplete epoch")
    with args.out.open("x") as f:
        json.dump(plan, f, separators=(",", ":"))
    print(digest(args.out), plan["sizes"], len(plan["val"]))


if __name__ == "__main__":
    main()
