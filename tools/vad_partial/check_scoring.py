"""Isolated CPU check of export, empty inputs and map scoring, never an evaluation."""
from pathlib import Path
import tempfile

import evaluate
import experiment as ex
import mmcv
from mmcv.parallel import collate
import torch
from projects.mmdet3d_plugin.datasets.vad_custom_nuscenes_eval import load_prediction, DetectionBox


def main():
    assert not torch.cuda.is_available()
    ex.setup()
    mean_ap = evaluate.scoring_modules()
    cfg = ex.config("val")
    ds = ex.dataset_for("val", cfg, ex.manifest("val"))
    ds.is_vis_on_test = False
    evaluate.map_ground_truth(ds)
    truth = ex.read(Path(ds.map_ann_file))["GTs"]
    empty = next(i for i, row in enumerate(ds.data_infos)
                 if not (row["num_lidar_pts"] > 0).any() and row["fut_valid_flag"])
    idx = [0, 1, empty, len(ds)-1]
    assert len(set(idx)) == 4
    cfg.model.train_cfg = None
    model = ex.model_for(cfg, ex.RUNS/"m0/resume.pth")
    model.CLASSES = ds.CLASSES
    model.eval()
    predictions = []
    with torch.no_grad():
        for i in idx:
            batch = evaluate.unwrap(collate([ds[i]], samples_per_gpu=1))
            item = model(return_loss=False, rescale=True, **batch)[0]
            row = item["metric_results"]
            assert bool(row["fut_valid_flag"]) == bool(ds.data_infos[i]["fut_valid_flag"])
            assert all(torch.isfinite(torch.as_tensor(v)) for v in row.values())
            predictions.append(item["pts_bbox"])
            print("Inferred", i, len(item["pts_bbox"]["boxes_3d"]))
    ds.data_infos = [ds.data_infos[i] for i in idx]
    targets = [truth[i] for i in idx]
    tokens = [row["token"] for row in ds.data_infos]
    with tempfile.TemporaryDirectory(dir="checks", prefix="export_") as tmp:
        path = ds._format_bbox(predictions, jsonfile_prefix=tmp, score_thresh=0.2)
        boxes, _ = load_prediction(path, ds.custom_eval_detection_configs.max_boxes_per_sample, DetectionBox)
        assert set(boxes.sample_tokens) == set(tokens)
        maps = mmcv.load(path)["map_results"]
        assert list(maps) == tokens and [t["sample_token"] for t in targets] == tokens
        kwargs = dict(cls_names=ds.MAPCLASSES, pc_range=ds.pc_range,
                      num_pred_pts_per_instance=ds.fixed_num, nproc=2)
        gen, gt = mean_ap.format_res_gt_by_classes(path, maps, targets,
                     eval_use_same_gt_sample_num_flag=ds.eval_use_same_gt_sample_num_flag, **kwargs)
        for threshold in (0.5, 1.0, 1.5):
            value, details = mean_ap.eval_map(maps, targets, gen, gt, threshold=threshold, metric="chamfer", **kwargs)
            assert 0 <= value <= 1.00001 and len(details) == len(ds.MAPCLASSES)
    report = dict(test_only=True, frames=tokens, empty_lidar=tokens[2], invalid_horizon=tokens[3],
                  thresholds=[0.5, 1.0, 1.5], detection_export=True, map_scoring=True)
    ex.write(Path("checks/score_smoke.json"), report)
    print("EXPORT_OK", report)


if __name__ == "__main__":
    main()
