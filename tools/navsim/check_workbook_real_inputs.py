"""Read-only real NAVSIM sensor/static-target acceptance. No optimizer."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle

import torch
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, NAVSIM_INTERVAL_LENGTH
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.agents.transfuser.transfuser_features import TransfuserFeatureBuilder, TransfuserTargetBuilder
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from workbook_targets import static_config, targets


class Hidden(dict):
    def __getitem__(self, key):
        if key == 'anns':
            raise AssertionError('Unpurchased object annotations accessed')
        return super().__getitem__(key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--logs', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = static_config(TransfuserConfig())
    h, f = 4, 10
    planning_future = 8
    assert NAVSIM_INTERVAL_LENGTH == .5
    sensors = SensorConfig(cam_f0=[h-1], cam_l0=[h-1], cam_r0=[h-1], lidar_pc=[h-1],
        cam_l1=False, cam_l2=False, cam_r1=False, cam_r2=False, cam_b0=False)
    builder = TransfuserTargetBuilder(TrajectorySampling(time_horizon=4., interval_length=.5), cfg)
    features = TransfuserFeatureBuilder(cfg)
    failures = []
    log_root = args.logs or args.data/'navsim_logs/trainval'
    paths = sorted(log_root.glob('*.pkl'))[:20]
    if not paths:
        raise FileNotFoundError('No log PKLs in explicit directory: ' + str(log_root))
    for path in paths:
        with path.open('rb') as stream:
            frames = pickle.load(stream)
        if len(frames) < h+f:
            failures.append(dict(log=path.name, error='too short'))
            continue
        window = frames[:h+f]
        if not window[h-1]['roadblock_ids']:
            failures.append(dict(log=path.name, error='no route in first window'))
            continue
        try:
            agent = AgentInput.from_scene_dict_list([Hidden(row) for row in window],
                args.data/'sensor_blobs/trainval', h, sensors)
            x = features.compute_features(agent)
            scene = Scene.from_scene_dict_list(window, args.data/'sensor_blobs/trainval', h, f, sensors)
            native = builder.compute_targets(scene)
        except (FileNotFoundError, OSError) as error:
            failures.append(dict(log=path.name, error=str(error)))
            continue
        outputs = {}
        for policy in ('P', 'D', 'M', 'DM'):
            guarded = window if 'D' in policy else [Hidden(row) for row in window]
            def maps(name):
                if 'M' not in policy:
                    raise AssertionError('Unpurchased map accessed')
                return Scene._build_map_api(name)
            y = targets(guarded[:h+planning_future], h, planning_future, policy, builder, maps)
            for key in y:
                torch.testing.assert_close(y[key], native[key], atol=1e-6, rtol=1e-6)
                assert torch.isfinite(y[key]).all()
            outputs[policy] = list(y)
        assert all(torch.isfinite(v).all() for v in x.values())
        assert set(native['bev_semantic_map'].unique().tolist()) <= {0, 1, 2, 3}
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({'features': x, 'targets': native}, args.out/'diagnostic_fixture.pt')
        result = dict(log=path.stem, anchor=window[h-1]['token'],
            timestamps=[r['timestamp'] for r in window], history=h, context_future=f,
            planning_future=planning_future, interval=.5,
            input_shapes={k: list(v.shape) for k, v in x.items()}, permissions=outputs,
            static_classes=cfg.num_bev_classes, map_location=window[h-1]['map_location'],
            native_target_match=True, hidden_object_guard=True, hidden_map_guard=True,
            earlier_failed_candidates=failures, optimizer_updates=0, fixture_for_diagnostics_only=True)
        (args.out/'inputs.json').write_text(json.dumps(result, indent=2))
        print('WORKBOOK_REAL_INPUTS_DONE', json.dumps(result), flush=True)
        return
    raise RuntimeError('No complete real sample found: ' + json.dumps(failures))


if __name__ == '__main__':
    main()
