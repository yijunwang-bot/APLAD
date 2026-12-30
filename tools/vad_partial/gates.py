import hashlib
import pickle
from pathlib import Path
import random

import numpy as np
import torch
from mmcv.parallel import DataContainer
from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import VADCustomNuScenesDataset


def install_inputs(group, manifest):
    records = manifest["samples"]
    dataset = VADCustomNuScenesDataset
    native_load = dataset.load_annotations
    native_prepare = dataset.prepare_train_data
    agent_keys = ("gt_agent_fut_trajs", "gt_agent_fut_masks", "gt_agent_fut_goal",
                  "gt_agent_lcf_feat", "gt_agent_fut_yaw")
    box_keys = ("gt_boxes", "gt_names", "gt_velocity", "valid_flag", "num_lidar_pts", "num_radar_pts")

    def task(token):
        return records[token]["random_task"] if group == "random" else group

    def load(self, path):
        frames = native_load(self, path)
        assert {f["token"] for f in frames} == set(records)
        for frame in frames:
            policy = task(frame["token"])
            assert policy in ("full", "det", "motion", "map", "plan")
            if policy in ("map", "plan"):
                for key in agent_keys + box_keys:
                    if key in frame:
                        frame[key] = frame[key][:0].copy()
            elif policy == "det":
                for key in agent_keys:
                    frame[key] = np.zeros_like(frame[key])
            elif policy == "motion":
                for key in ("gt_agent_fut_goal", "gt_agent_lcf_feat", "gt_agent_fut_yaw"):
                    frame[key] = np.zeros_like(frame[key])
        return frames

    def vectors(self, example, input_dict):
        token = input_dict["sample_idx"]
        if task(token) in ("full", "map"):
            with (Path("inputs/maps")/manifest["split"]/(token+".pkl")).open("rb") as stream:
                pose, labels, geometry = pickle.load(stream)
            assert all(np.array_equal(input_dict[k], v) for k, v in pose.items())
            assert geometry.fixed_num == self.fixed_num and geometry.patch_size == self.patch_size
            example["map_gt_labels_3d"] = DataContainer(labels, cpu_only=False)
            example["map_gt_bboxes_3d"] = DataContainer(geometry, cpu_only=True)
            return example
        example["map_gt_labels_3d"] = DataContainer(torch.empty(0, dtype=torch.long), cpu_only=False)
        example["map_gt_bboxes_3d"] = DataContainer(None, cpu_only=True)
        return example

    def prepare(self, index):
        assert self.filter_empty_gt is False
        token = self.data_infos[index]["token"]
        key = "42:{}:{}".format(getattr(self, "epoch", 0), token)
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        saved_py, saved_np = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                random.seed(seed)
                np.random.seed(seed)
                torch.random.default_generator.manual_seed(seed)
                result = native_prepare(self, index)
                if result is None:
                    raise RuntimeError("Frame cannot be replaced in this controlled trial: " + token)
                return result
        finally:
            random.setstate(saved_py)
            np.random.set_state(saved_np)

    dataset.load_annotations = load
    dataset.vectormap_pipeline = vectors
    dataset.prepare_train_data = prepare
