"""Precompute native map geometry on node 11; no augmentation or shifts cached."""
import multiprocessing as mp
import pickle
from pathlib import Path
from types import SimpleNamespace

import experiment as ex
from nuscenes.nuscenes import NuScenes
from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import (
    VADCustomNuScenesDataset as VADData, VectorizedLocalMap)


def vectorize(record):
    split, row = record
    token = row["sample_idx"]
    target = Path("inputs/maps") / split / (token + ".pkl")
    if target.exists():
        return
    data = VADData.vectormap_pipeline(MAP, {}, row)
    labels = data["map_gt_labels_3d"].data
    geometry = data["map_gt_bboxes_3d"].data
    assert len(labels) == len(geometry.instance_list)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        pickle.dump((row, labels, geometry), stream, protocol=4)
    tmp.replace(target)


def main():
    global MAP
    ex.setup()
    cfg = ex.config("m0").data.train
    bounds = cfg.pc_range
    size = (bounds[4]-bounds[1], bounds[3]-bounds[0])
    MAP = SimpleNamespace(vector_map=VectorizedLocalMap(cfg.data_root, patch_size=size,
                          map_classes=cfg.map_classes, fixed_ptsnum_per_line=cfg.map_fixed_ptsnum_per_line))
    nusc = NuScenes(version="v1.0-trainval", dataroot=cfg.data_root)
    rows = []
    for split in ("m0", "update"):
        (Path("inputs/maps") / split).mkdir(exist_ok=True, parents=True)
        for token in ex.read(Path("inputs/"+split+".json"))["samples"]:
            s = nusc.get("sample", token)
            log = nusc.get("log", nusc.get("scene", s["scene_token"])["log_token"])
            sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            rows.append((split, dict(sample_idx=token, map_location=log["location"],
                                     ego2global_rotation=ep["rotation"], ego2global_translation=ep["translation"],
                                     lidar2ego_rotation=cs["rotation"], lidar2ego_translation=cs["translation"])))
    del nusc
    with mp.get_context("fork").Pool(4) as pool:
        for j, _ in enumerate(pool.imap_unordered(vectorize, rows, chunksize=5), start=1):
            if j % 100 == 0:
                print("Maps", j, len(rows))
    ex.write(Path("checks/maps.json"), dict(frames=len(rows), patch=size,
             map_classes=cfg.map_classes, pts=cfg.map_fixed_ptsnum_per_line))
    print("Maps ready", len(rows))


if __name__ == "__main__":
    main()
