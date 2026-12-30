"""Validate trial evidence on the training node before comparing outcomes."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import pickle

import numpy as np

import experiment as ex
from evaluate import summarize
from train import audit_trace

ALL = ("m0",)+ex.GROUPS
EXPECTED = [("m0",50)] + [(g,e) for g in ex.GROUPS for e in ex.EPOCHS]
LABELS = dict(plan=["ego_plan"], det=["ego_plan", "object_boxes_and_classes"],
              map=["ego_plan", "vector_map"],
              motion=["ego_plan","object_boxes_and_classes","agent_future_trajectories_and_masks"])
LABELS["full"] = LABELS["motion"] + ["vector_map"]
FIELDS = ("plan_L2_m", "box_collision_pct")
MAP_SHA = "682ec9a31ade84318022def2f718dfcf00ee5e3bad2852d1ed8c12f468dfb357"


def training(specs, final):
    verified, orders = {}, {}
    for group in ALL:
        root = ex.RUNS/group
        if not (root/"progress.json").exists() and not final:
            continue
        protocol = ex.read(root/"protocol.json")
        n = ex.read(root/"progress.json")["epoch"]
        assert 1 <= n <= 50 and (not final or n == 50)
        split = "m0" if group == "m0" else "update"
        info, samples = specs[split], specs[split]["samples"]
        task = "full" if group == "m0" else group
        parent = ex.INITIAL if group == "m0" else verified["m0"]["checkpoints"]["50"]
        assert protocol == dict(group=group, task=task, batch=5, epochs=50, lr=0.000125, seed=42,
                                input_sha=info["audit"]["sha256"], parent=parent,
                                manifest=ex.digest(ex.INPUTS/(split+".json")))
        checkpoints = {}
        for i in range(1, n+1):
            audit = ex.read(root/("audit_%02d.json" % i))
            path = root/("trace_%02d.jsonl" % i)
            trace = [json.loads(row) for row in path.read_text().splitlines()]
            assert len(trace) == len(samples)
            assert all(r["labels_used"] == LABELS[r["task"]] for r in trace)
            result = audit_trace(path, samples, task, [r["token"] for r in trace], 5)
            assert result["tasks"] == audit["tasks"] and result["order"] == audit["order"]
            last = audit["last"]
            assert last["epoch"] == i and last["step"] == last["steps"] == math.ceil(len(samples)/5)
            assert last["frames"] == (len(samples)%5 or 5)
            if split == "update":
                assert orders.setdefault(i,result["order"]) == result["order"]
            if i in ex.EPOCHS:
                checkpoint = root/("epoch_%d.pth" % i)
                assert ex.digest(checkpoint) == audit["sha256"]
                checkpoints[str(i)] = audit["sha256"]
        verified[group] = dict(protocol=protocol, epochs=n, frames_checked=n*len(samples),
                               checkpoints=checkpoints, last_order=audit["order"], tasks=audit["tasks"])
        print("AUDIT", group, n, "epochs", n*len(samples), "frames", audit["tasks"])
    if final:
        assert set(verified) == set(ALL) and len(orders) == 50
        assert len({verified[g]["checkpoints"][str(e)] for g,e in EXPECTED}) == len(EXPECTED)
    return verified


def scores(group, epoch, expected, val, ckpt_sha):
    root = Path("eval")/group/str(epoch)
    report = ex.read(root/"summary.json")
    assert report["val_sha"] == val["audit"]["sha256"] and report["map_sha"] == MAP_SHA
    assert report["checkpoint_sha"] == ckpt_sha
    assert report["frame_sha"] == ex.digest(root/"per_frame.json")
    frames = ex.read(root/"per_frame.json")
    assert [(f["token"], f["scene"], f["fut_valid_flag"]) for f in frames] == expected
    assert all(report[key] == value for key,value in summarize(frames).items())
    metrics = report["metrics"]
    for key in ("pts_bbox_NuScenes/mAP","pts_bbox_NuScenes/NDS","NuscMap_chamfer/mAP"):
        assert 0 <= metrics[key] <= 1.00001
    row = dict(group=group,epoch=epoch,checkpoint=ckpt_sha,valid_frames=report["valid_frames"])
    for field in FIELDS:
        row.update({field+"_"+k:report[field][k] for k in ("1s","2s","3s","avg")})
    row.update(det_mAP=metrics["pts_bbox_NuScenes/mAP"], NDS=metrics["pts_bbox_NuScenes/NDS"],
               map_mAP=metrics["NuscMap_chamfer/mAP"])
    for cls in ("divider","ped_crossing","boundary"):
        row[cls+"_AP"] = metrics["NuscMap_chamfer/"+cls+"_AP"]
    for cls in ("car","pedestrian"):
        for stat in ("ADE","FDE","MR","EPA","gt","matched_ade","matched_fde","coverage"):
            row[cls+"_"+stat] = report[cls][stat]
    arrays = np.asarray([[sum(f["plan_L2_%ds"%i] for i in (1,2,3))/3,
                          100*sum(f["plan_obj_box_col_%ds"%i] for i in (1,2,3))/3]
                        for f in frames if f["fut_valid_flag"]], dtype=np.float64)
    assert np.isfinite(arrays).all() and arrays.shape == (5119,2)
    assert np.allclose(arrays.mean(axis=0), [row[k+"_avg"] for k in FIELDS])
    return row, arrays


def paired(values, baseline, scenes):
    # Resample whole validation scenes, retaining the frame-weighted estimand.
    diff = values - baseline
    labels, ids = np.unique(scenes,return_inverse=True)
    assert len(labels) == 150
    counts = np.bincount(ids)
    sums = np.stack([np.bincount(ids, weights=diff[:,i]) for i in range(2)], axis=1)
    rng = np.random.default_rng(42)
    draw = rng.integers(len(labels),size=(5000,len(labels)))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1,keepdims=True)
    result = {}
    for j,name in enumerate(FIELDS):
        lo,hi = np.percentile(boot[:,j],[2.5,97.5])
        result[name] = dict(delta=diff[:,j].mean(), ci95=[lo,hi],
                            scenes_better=int((sums[:,j] < -1e-10).sum()),
                            scenes_worse=int((sums[:,j] > 1e-10).sum()))
    return result


def main(final):
    specs = {k:ex.manifest(k) for k in ("m0","update","val")}
    assert len(set().union(*(s["scenes"] for s in specs.values()))) == 290
    assert len(set().union(*(s["samples"] for s in specs.values()))) == 11632
    assert Counter(x["random_task"] for x in specs["update"]["samples"].values()) == dict(det=917,map=921,motion=962)
    assert ex.digest(ex.INPUTS/"val/map_gt.json") == MAP_SHA
    audit = training(specs, final)
    with (ex.INPUTS/"val/train.pkl").open("rb") as f:
        infos = pickle.load(f)["infos"]
    expected = [(r["token"], r["scene_token"], bool(r["fut_valid_flag"]))
                for r in sorted(infos,key=lambda r:r["timestamp"])]
    scenes = [scene for _,scene,valid in expected if valid]
    records, arrays, comparisons = [], {}, []
    for g,n in EXPECTED:
        if not final and not (Path("eval")/g/str(n)/"summary.json").exists():
            continue
        row, arrays[g,n] = scores(g,n,expected,specs["val"],audit[g]["checkpoints"][str(n)])
        records.append(row)
    for (g,n), values in arrays.items():
        for ref in [("m0",50),("plan",n),("full",n)]:
            if g != "m0" and g != ref[0] and ref in arrays:
                comparisons.append(dict(group=g, epoch=n, reference=ref[0],
                                        **paired(values,arrays[ref],scenes)))
    assert not final or len(records) == 31
    out = Path("reports")
    out.mkdir(exist_ok=True)
    tag = "final" if final else "interim"
    ex.write(out/(tag+".json"),dict(complete=final, training=audit, scores=records,
                                   comparisons=comparisons, expected=len(EXPECTED)))
    if records:
        with (out/(tag+".csv")).open("w",newline="") as target:
            writer = csv.DictWriter(target,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(tag,len(records),"/",len(EXPECTED),"assessments",len(comparisons),"paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true")
    main(parser.parse_args().final)
