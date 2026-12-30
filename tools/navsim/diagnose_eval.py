"""Independent paired validation of TransFuser models, no gradient or running-stat updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import torch
from torch.utils.data import default_collate

from cold_start import save_json, settings
from diagnose_training import validate, read
from partial_training import data, load_model
from training import _loader
from compare import sha


@torch.inference_mode()
def evaluate(model, loader):
    dist, pred_length, true_length, speed_errors, stop_errors, velocities = [], [], [], [], [], []
    argmax_counts = torch.zeros(4, dtype=torch.long)
    model.eval()
    for x, y in loader:
        out = model(x)
        xy = out["trajectory"][..., :2].double()
        gt = y["trajectory"][..., :2].double()
        if not torch.isfinite(xy).all():
            raise ValueError("non-finite trajectory")
        dt = torch.arange(1, 9, dtype=torch.float64) * 0.5
        # Current velocity in the local ego coordinate system; no future inputs.
        vel = x["status_feature"][:, 4:6].double()
        cv = vel[:, None, :] * dt[None, :, None]
        dist.append(((xy - gt) ** 2).sum(2).sqrt())
        pred_length.append(xy[:, -1].norm(dim=1))
        true_length.append(gt[:, -1].norm(dim=1))
        velocities.append(vel.norm(dim=1))
        stop_errors.append(gt.norm(dim=2))
        speed_errors.append((cv - gt).norm(dim=2))
        argmax_counts += torch.bincount(out["bev_semantic_map"].argmax(1).flatten(), minlength=4)
    e = torch.cat(dist)
    speed = torch.cat(velocities)
    pred = torch.cat(pred_length)
    gt = torch.cat(true_length)
    return dict(n=len(e), ade=e.mean().item(), fde=e[:, -1].mean().item(),
                ade_each=e.mean(1).tolist(), fde_each=e[:, -1].tolist(), predicted=pred.mean().item(),
                pred_std=pred.std().item(), actual=gt.mean().item(), actual_std=gt.std().item(),
                pred_each=pred.tolist(), true_each=gt.tolist(), speed=speed.tolist(),
                cv_ade=torch.cat(speed_errors).mean().item(), stop_ade=torch.cat(stop_errors).mean().item(),
                map_counts=argmax_counts.tolist())


def check(args, arm):
    ref = read(args.d1 / "verified.json")
    if arm == "M0":
        path = args.m0 / "M0.pt"
        prior = ref[arm]
    elif arm in ref:
        path = args.d1 / (arm + ".pt")
        prior = ref[arm]
    else:
        path = args.out / (arm + ".pt")
        prior = read(args.out / (arm + ".json"))
    if arm != "M0" and sha(path) != prior["sha256"]:
        raise ValueError("Checkpoint changed: " + arm)
    model = load_model(path, *settings())
    result = {}
    for split, root in [("val", args.m0), ("fresh", args.out / "fresh")]:
        manifest = read(root / "manifest.json")
        result[split] = evaluate(model, _loader(root, manifest, "val", 7))
    for field in ("ade_each", "fde_each"):
        if max(abs(x-y) for x, y in zip(result["val"][field], prior[field])) > 1e-5:
            raise ValueError("Mismatch on original holdout: " + arm)
    if arm in ("P", "F", "M0", "P_lr10", "F_lr10"):
        # Training subset is diagnostic only and never pooled with validation.
        train = [default_collate([data(args.d1, i) for i in range(j, j+5)]) for j in range(0, 20, 5)]
        result["train20"] = evaluate(model, train)
    save_json(args.out / ("scores_" + arm + ".json"), result)
    print(arm, [(k, round(v["ade"], 5), round(v["predicted"], 4)) for k, v in result.items()], flush=True)


def main():
    parser = argparse.ArgumentParser()
    for k in ("m0", "d1", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    validate(args)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(check, args, arm) for arm in args.arms]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
