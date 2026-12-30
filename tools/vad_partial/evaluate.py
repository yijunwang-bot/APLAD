"""Run official sequential VAD inference, then score detections and maps on CPU."""
import argparse
import fcntl
import math
from pathlib import Path
import statistics
import sys
from functools import partial
from unittest.mock import patch

import experiment as ex
import torch
from mmcv.parallel import DataContainer, MMDataParallel
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from projects.mmdet3d_plugin.VAD.planner.metric_stp3 import PlanningMetric


_native_collision = PlanningMetric.evaluate_coll


def collision_on_cpu(self, trajs, gt_trajs, segmentation):
    # Upstream occupancy and time indices are CPU tensors, including during CUDA inference.
    return _native_collision(self, trajs.detach().cpu(), gt_trajs.detach().cpu(),
                             segmentation.detach().cpu())


def scoring_modules():
    # The upstream Chamfer module imports this dependency for its Frechet branch.
    root = Path("eval_deps/similaritymeasures-0.7.0").resolve()
    if root.is_dir():
        sys.path.insert(0, str(root))
    import similaritymeasures
    from projects.mmdet3d_plugin.datasets.map_utils import mean_ap
    print("Scoring dependency", similaritymeasures.__file__)
    return mean_ap


def summarize(rows, expected_total=6019, expected_valid=5119):
    valid = [row for row in rows if row["fut_valid_flag"]]
    assert len(rows) == expected_total and len(valid) == expected_valid
    result = dict(total_frames=len(rows), valid_frames=len(valid))
    for name, key, scale in (("plan_L2_m", "plan_L2", 1), ("box_collision_pct", "plan_obj_box_col", 100)):
        terms = {str(i)+"s": scale*statistics.mean(r[key+"_"+str(i)+"s"] for r in valid)
                 for i in (1, 2, 3)}
        assert min(terms.values()) >= 0 and (scale == 1 or max(terms.values()) <= 100)
        terms["avg"] = statistics.mean(terms.values())
        result[name] = terms
    for cls in ("car", "pedestrian"):
        def total(field):
            return sum(r[field+"_"+cls] for r in rows)
        gt, short, full = total("gt"), total("cnt_ade"), total("cnt_fde")
        assert 0 <= full <= gt and full <= short
        result[cls] = dict(gt=gt, matched_ade=short, matched_fde=full,
                           coverage=full/gt if gt else None,
                           ADE=total("ADE")/short if short else None,
                           FDE=total("FDE")/full if full else None,
                           MR=total("MR")/full if full else None,
                           EPA=(total("hit")-0.5*total("fp"))/gt if gt else None)
    return result


def map_ground_truth(ds):
    path = Path(ds.map_ann_file)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            ds._format_gt()
        truth = ex.read(path)["GTs"]
        assert [r["sample_token"] for r in truth] == [r["token"] for r in ds.data_infos]
        sha = ex.digest(path)
        print("Verified validation map GT", len(truth), sha)
        return sha


def unwrap(row):
    if isinstance(row, DataContainer):
        assert len(row.data) == 1
        return row.data[0]
    if isinstance(row, list):
        return [unwrap(v) for v in row]
    if isinstance(row, dict):
        return {k: unwrap(v) for k, v in row.items()}
    return row


def infer(cfg, ds, ckpt, out, smoke, allow_cpu=False):
    PlanningMetric.evaluate_coll = collision_on_cpu
    ds.is_vis_on_test = False
    cuda = torch.cuda.is_available()
    if not (cuda or smoke or allow_cpu):
        raise RuntimeError("Full CPU inference requires --allow-cpu")
    # CPU outputs may retain worker-shared storages for the full validation run.
    workers = 0 if smoke or not cuda else 4
    loader = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=workers, dist=False, shuffle=False)
    cfg.model.train_cfg = None
    if ckpt is not None:
        cfg.model.pretrained = None
    model = ex.model_for(cfg, ckpt)
    model.CLASSES = ds.CLASSES
    if cuda:
        model = MMDataParallel(model.cuda(), device_ids=[0])
    else:
        torch.set_num_threads(4)
    model.eval()
    predictions, rows = [], []
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            meta = batch["img_metas"][0].data[0][0]
            info = ds.data_infos[idx]
            assert (meta["sample_idx"], meta["scene_token"]) == (info["token"], info["scene_token"])
            result = model(return_loss=False, rescale=True, **(batch if cuda else unwrap(batch)))[0]
            metrics = result["metric_results"]
            assert bool(metrics["fut_valid_flag"]) == bool(info["fut_valid_flag"])
            rows.append(dict(token=info["token"], scene=info["scene_token"],
                             **{key: float(value) for key, value in metrics.items()}))
            predictions.append(result["pts_bbox"])
            if smoke and idx == 2:
                for row in rows:
                    assert {"gt_car", "cnt_ade_car", "cnt_fde_pedestrian", "plan_L2_3s", "plan_obj_box_col_3s"} <= row.keys()
                for pred in predictions:
                    assert {"boxes_3d", "scores_3d", "trajs_3d", "map_pts_3d", "ego_fut_preds"} <= pred.keys()
                ex.write(Path("checks/smoke_inference.json"), dict(tokens=[r["token"] for r in rows],
                         metrics=sorted(rows[0]), predictions=sorted(predictions[0]), cuda=cuda,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
                         device=torch.cuda.get_device_name() if cuda else 'cpu'))
                print("Inference smoke OK", sorted(predictions[0]))
                return
            if (idx+1) % 100 == 0:
                print("Validation", idx+1, "/", len(ds))
    summary = summarize(rows)
    ex.write(out/"per_frame.json", rows)
    map_hash = map_ground_truth(ds)
    path = ds._format_bbox(predictions, jsonfile_prefix=str(out), score_thresh=0.2)
    summary.update(checkpoint_sha=ex.digest(ckpt), predictions=path, prediction_sha=ex.digest(Path(path)),
                   val_sha=ex.digest(ex.INPUTS/"val/train.pkl"), map_sha=map_hash,
                   frame_sha=ex.digest(out/"per_frame.json"))
    ex.write(out/"inference.json", summary)
    print("INFERENCE_DONE", summary)


def score(ds, ckpt, out):
    mean_ap = scoring_modules()
    summary = ex.read(out/"inference.json")
    assert summary["checkpoint_sha"] == ex.digest(ckpt)
    assert summary["prediction_sha"] == ex.digest(Path(summary["predictions"]))
    assert summary["val_sha"] == ex.digest(ex.INPUTS/"val/train.pkl")
    assert summary["frame_sha"] == ex.digest(out/"per_frame.json")
    assert summary["map_sha"] == map_ground_truth(ds)
    rows = ex.read(out/"per_frame.json")
    assert [r["token"] for r in rows] == [r["token"] for r in ds.data_infos]
    assert all(summary[k] == v for k, v in summarize(rows).items())
    # Only change parallelism, not VAD's thresholds, extent or scoring code.
    with patch.object(mean_ap, "format_res_gt_by_classes", partial(mean_ap.format_res_gt_by_classes, nproc=4)), \
         patch.object(mean_ap, "eval_map", partial(mean_ap.eval_map, nproc=4)):
        detail = ds._evaluate_single(summary["predictions"], map_metric="chamfer")
    summary["metrics"] = {k: float(v) for k, v in detail.items()
                          if k.startswith("NuscMap_") or k in ("pts_bbox_NuScenes/mAP", "pts_bbox_NuScenes/NDS")}
    required = {"pts_bbox_NuScenes/mAP", "pts_bbox_NuScenes/NDS", "NuscMap_chamfer/mAP"}
    required.update("NuscMap_chamfer/"+cls+"_AP" for cls in ds.MAPCLASSES)
    assert required <= summary["metrics"].keys()
    assert all(math.isfinite(v) and 0 <= v <= 1.00001 for v in summary["metrics"].values())
    ex.write(out/"summary.json", summary)
    print("EVAL_DONE", summary)


def main(args):
    ex.setup()
    cfg = ex.config("val")
    spec = ex.manifest("val")
    ds = ex.dataset_for("val", cfg, spec)
    if args.action == "map":
        return map_ground_truth(ds)
    if args.action == "smoke":
        cfg.model.pretrained = dict(img=str(ex.RESNET))
        return infer(cfg, ds, None, None, True)
    ckpt = ex.RUNS / args.group / ("epoch_%d.pth" % args.epoch)
    audit = ex.read(ckpt.parent/("audit_%02d.json" % args.epoch))
    assert audit["sha256"] == ex.digest(ckpt)
    out = Path("eval") / args.group / str(args.epoch)
    out.mkdir(parents=True, exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "score":
            score(ds, ckpt, out)
        else:
            infer(cfg, ds, ckpt, out, False, args.allow_cpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("map", "smoke", "infer", "score"))
    parser.add_argument("--group", choices=("m0",)+ex.GROUPS)
    parser.add_argument("--epoch", type=int, choices=ex.EPOCHS)
    parser.add_argument("--allow-cpu", action="store_true")
    main(parser.parse_args())
