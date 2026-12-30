"""N01 hardware/forward probe only. No labels, optimizer, or training loop."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import pickle
import subprocess
import time
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', type=Path)
    mode.add_argument('--synthetic', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) > 10:
        raise RuntimeError('CPU limit must be <=10')
    for _ in range(2):
        raw = subprocess.check_output(['nvidia-smi', '-i', args.gpu_uuid,
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        memory, utilization = map(int, next(csv.reader(raw.splitlines())))
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
            '--format=csv,noheader'], text=True)
        if memory > 100 or utilization != 0 or any(r[0].strip() == args.gpu_uuid for r in csv.reader(apps.splitlines()) if r):
            raise RuntimeError('GPU occupied; not starting probe')
        time.sleep(3)
    import torch
    import timm
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1 or '2080 Ti' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected one explicitly bound 2080Ti')
    config = TransfuserConfig()
    if args.synthetic:
        values = dict(camera_feature=torch.zeros(3, config.camera_height, config.camera_width),
            lidar_feature=torch.zeros((2 if config.use_ground_plane else 1) * config.lidar_seq_len,
                                     config.lidar_resolution_height, config.lidar_resolution_width),
            status_feature=torch.zeros(8))
    else:
        plan = json.loads(args.plan.read_text())
        log, token, *_ = plan['train'][0]
        feature = Path(plan['cache'])/log/token/'transfuser_feature.gz'
        with gzip.open(feature, 'rb') as stream:
            values = pickle.load(stream)
    factory = timm.create_model
    with patch.object(timm, 'create_model', side_effect=lambda *a, **kw: factory(*a, **dict(kw, pretrained=False))):
        model = TransfuserModel(TrajectorySampling(time_horizon=4., interval_length=.5), config).cuda().eval()
    batch = {k: v.unsqueeze(0).cuda() for k, v in values.items()}
    with torch.no_grad():
        prediction = model(batch)
    torch.cuda.synchronize()
    assert all(torch.isfinite(v).all() for v in prediction.values() if isinstance(v, torch.Tensor))
    result = dict(stage='N01_forward_probe_only', gpu_uuid=args.gpu_uuid,
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        inputs={k: list(v.shape) for k, v in batch.items()},
        outputs={k: list(v.shape) for k, v in prediction.items() if isinstance(v, torch.Tensor)},
        peak_mib=torch.cuda.max_memory_allocated()/2**20, optimizer_updates=0,
        random_initialization=True, synthetic_input=args.synthetic, M0_accepted=False,
        baseline='native config; not new static-map baseline')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print('WORKBOOK_GPU_PROBE_DONE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
