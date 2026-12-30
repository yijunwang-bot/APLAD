"""Read-only native sensor/feature audit; no model, targets, or optimizer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import time
from unittest.mock import patch

import numpy as np


class Hidden(dict):
    def __getitem__(self, key):
        if key == 'anns':
            raise AssertionError('Unpurchased object annotations accessed')
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == 'anns':
            raise AssertionError('Unpurchased object annotations accessed')
        return super().get(key, default)


def calibration(camera):
    rotation = np.asarray(camera.sensor2lidar_rotation)
    translation = np.asarray(camera.sensor2lidar_translation)
    intrinsics = np.asarray(camera.intrinsics)
    if rotation.shape != (3, 3) or translation.shape != (3,) or intrinsics.shape != (3, 3):
        raise ValueError('Unexpected camera calibration dimensions')
    if not all(np.isfinite(x).all() for x in (rotation, translation, intrinsics)):
        raise ValueError('Nonfinite calibration')
    if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5, rtol=1e-5):
        raise ValueError('Camera rotation is not orthonormal')
    if not np.isclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=1e-5):
        raise ValueError('Camera rotation is not proper')
    if min(intrinsics[0, 0], intrinsics[1, 1]) <= 0 or not np.isclose(intrinsics[2, 2], 1):
        raise ValueError('Invalid camera intrinsics')


def main():
    parser = argparse.ArgumentParser()
    for name in ('inventory', 'logs', 'sensors', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    assert not args.out.exists(), 'Do not overwrite previous audit evidence'
    if args.limit is not None and args.limit < 1:
        raise ValueError('Limit must be positive')
    import cv2
    import torch
    from navsim.common.dataclasses import AgentInput, Scene, SensorConfig
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_features import TransfuserFeatureBuilder
    from workbook_sensor_audit import within
    assert not torch.cuda.is_available(), 'Sensor audit must be CPU-only'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    inventory = json.loads(args.inventory.read_text())
    history = inventory['official_history']
    sensors = SensorConfig(cam_f0=[history-1], cam_l0=[history-1], cam_r0=[history-1],
        lidar_pc=[history-1], cam_l1=False, cam_l2=False, cam_r1=False, cam_r2=False, cam_b0=False)
    builder = TransfuserFeatureBuilder(TransfuserConfig())
    results, began = [], time.perf_counter()
    expected = {'camera_feature': [3, 256, 1024], 'lidar_feature': [1, 256, 256], 'status_feature': [8]}
    with patch.object(Scene, '_build_map_api', side_effect=AssertionError('Unpurchased map API accessed')), \
         ThreadPoolExecutor(max_workers=args.workers) as pool:
        for entry in inventory['logs']:
            if args.limit is not None and len(results) >= args.limit:
                break
            with (args.logs/(entry['log_name']+'.pkl')).open('rb') as stream:
                rows = pickle.load(stream)
            anchors = entry['anchors']
            if args.limit is not None:
                anchors = anchors[:args.limit-len(results)]

            def check(anchor):
                item = dict(anchor_token=anchor['anchor_token'], log_name=entry['log_name'])
                try:
                    past = rows[anchor['start']:anchor['start']+history]
                    assert [r['token'] for r in past] == anchor['window_tokens'][:history]
                    current = past[-1]
                    for cam in ('CAM_L0', 'CAM_F0', 'CAM_R0'):
                        within(args.sensors, current['cams'][cam]['data_path'])
                    within(args.sensors, current['lidar_path'])
                    agent = AgentInput.from_scene_dict_list([Hidden(r) for r in past], args.sensors, history, sensors)
                    cameras = agent.cameras[-1]
                    image_shapes = {}
                    for name in ('cam_l0', 'cam_f0', 'cam_r0'):
                        camera = getattr(cameras, name)
                        calibration(camera)
                        image = camera.image
                        assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8
                        image_shapes[name] = list(image.shape)
                    cloud = agent.lidars[-1].lidar_pc
                    assert cloud.ndim == 2 and cloud.shape[0] == 6 and cloud.shape[1] > 0
                    nonfinite = int((~np.isfinite(cloud[:3]).all(axis=0)).sum())
                    features = builder.compute_features(agent)
                    shapes = {k: list(v.shape) for k, v in features.items()}
                    assert shapes == expected
                    assert all(torch.isfinite(v).all() for v in features.values())
                    assert 0 <= features['camera_feature'].min() and features['camera_feature'].max() <= 1
                    item.update(passed=True, image_shapes=image_shapes, lidar_points=cloud.shape[1],
                                nonfinite_xyz_points=nonfinite, feature_shapes=shapes)
                except Exception as error:
                    item.update(passed=False, error_type=type(error).__name__, error=str(error))
                return item

            results.extend(pool.map(check, anchors))
            print('DECODED_LOG', entry['log_name'], len(anchors),
                  'failed', sum(not r['passed'] for r in results), flush=True)
    passed = sum(r['passed'] for r in results)
    full = args.limit is None
    assert len(results) == (inventory['anchor_count'] if full else min(args.limit, inventory['anchor_count']))
    report = dict(status='full_native_sensor_audit' if full else 'partial_diagnostic_only',
                  inventory_sha=hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
                  inventory_count=inventory['anchor_count'], processed_count=len(results),
                  passed_count=passed, failed_count=len(results)-passed,
                  full_inventory_covered=full, expected_feature_shapes=expected,
                  workers=args.workers, torch_threads=1, seconds=time.perf_counter()-began,
                  native_dataclasses_sha=hashlib.sha256(Path(__import__('navsim.common.dataclasses', fromlist=['']).__file__).read_bytes()).hexdigest(),
                  native_features_sha=hashlib.sha256(Path(__import__('navsim.agents.transfuser.transfuser_features', fromlist=['']).__file__).read_bytes()).hexdigest(),
                  annotation_and_map_access_guards=True, model_calls=0, optimizer_updates=0,
                  limitations=['Current-frame three-camera/lidar contract, not all historical sensors',
                               'Calibration validity is not external geometric accuracy ground truth',
                               'No map labels or object targets audited; no training split frozen'],
                  results=results)
    args.out.write_text(json.dumps(report, indent=2))
    print('WORKBOOK_DECODE_AUDIT_DONE', len(results), passed, len(results)-passed, flush=True)


if __name__ == '__main__':
    main()
