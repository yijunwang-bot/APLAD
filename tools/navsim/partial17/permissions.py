"""Deterministic scene permissions, shared by all epochs and workers."""
import hashlib

TASKS = {"D": ("agent_states", "agent_labels"), "M": ("bev_semantic_map",)}


def permission(arm, row, split="train", seed=42):
    if split != "train" or row[2] == 0:
        return "DM"
    if arm == "R":
        raw = hashlib.sha256(f"{seed}:{row[0]}:{row[1]}".encode()).digest()
        return "D" if raw[0] < 128 else "M"
    if arm not in TASKS:
        raise ValueError(arm)
    return arm


def visible(y, mask):
    return {k: y[k] for k in ("trajectory",) +
            tuple(k for task in mask if task != "P" for k in TASKS[task])}


def counts(rows, arm, seed):
    masks = [permission(arm, r, seed=seed) for r in rows]
    return {k: sum(k in m for m in masks) for k in ("D", "M")}
