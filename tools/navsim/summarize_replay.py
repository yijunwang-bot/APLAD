"""Read committed round files, verify comparable arms and print a long-form CSV."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def verified_rows(folder, plan, required=False):
    arms = ("P", "F", "F_box01")
    signatures = {}
    for arm in arms:
        sig = read(folder / arm / "run.json")["signature"]
        if sig.pop("arm") != arm:
            raise ValueError("wrong arm")
        signatures[arm] = sig
    sig = signatures["F"]
    if any(s != sig for s in signatures.values()):
        raise ValueError("different training configurations")
    from replay_plan import digest
    if digest(plan) != sig["plan"]:
        raise ValueError("wrong plan file")
    data = read(plan)
    base = read(folder / "F/round_00.json")["val"]
    rows = []
    for i, count in enumerate(data["sizes"]):
        names = ("F",) if i == 0 else arms
        for arm in names:
            path = folder / arm / f"round_{i:02}.json"
            if not path.exists() and not required:
                continue
            item = read(path)
            val, train = item["val"], item.get("train", {})
            if item["round"] != i or val["n"] != len(data["val"]):
                raise ValueError(path)
            for key in ("cv_ade", "cv_fde", "gt_dist"):
                if not math.isclose(val[key], base[key], abs_tol=1e-7):
                    raise ValueError(f"validation mismatch: {path} {key}")
            if i and (train["samples"] != count or
                      train["updates"] != math.ceil(count / sig["batch"]) or
                      train["aux"] != (data["sizes"][0] if arm == "P" else count)):
                raise ValueError(f"training mismatch: {path}")
            rows.append(dict(round=i, arm=arm if i else "anchor", train=count,
                             aux=train.get("aux", count), updates=train.get("updates", 0),
                             val=val["n"], ade=val["ade"], fde=val["fde"],
                             cv_ade=val["cv_ade"], cv_fde=val["cv_fde"],
                             pred_dist=val["pred_dist"], gt_dist=val["gt_dist"],
                             miou=val["miou"], precision=val["vehicles"]["precision"],
                             recall=val["vehicles"]["recall"],
                             samples_s=train.get("samples_s"), val_seconds=val["seconds"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    result = verified_rows(args.runs, args.plan, args.require_all)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
