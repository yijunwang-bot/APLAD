"""Run four holdout evaluations on server 5, never preempt a busy GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import gpu_check
from paths import PYTHONPATH, SCRIPTS


def main(gpu):
    root = Path.cwd().resolve()
    assert root == Path('/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213')
    assert sys.executable == '/root/miniconda3/envs/runtime-hipad-env/bin/python'
    state = root/'holdout_log_disjoint_20261225/queue.json'
    state.parent.mkdir(exist_ok=True)
    with (state.parent/'.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group in ('det', 'map', 'motion', 'random'):
            out = state.parent/'eval'/group/'50'
            for action, result in (('infer', 'inference.json'), ('score', 'summary.json')):
                if (out/result).exists():
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', EXPECTED_GPU_UUID='',
                           PYTHONPATH=PYTHONPATH,
                           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
                if action == 'infer':
                    while True:
                        uuid = gpu_check.available(gpu, evaluation=True)
                        if uuid:
                            break
                        state.write_text(json.dumps(dict(group=group, action='waiting_idle_gpu', gpu=gpu)))
                        time.sleep(60)
                    order = sorted(gpu_check.query('gpu', 'pci.bus_id,uuid'))
                    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', EXPECTED_GPU_UUID=uuid,
                               CUDA_VISIBLE_DEVICES=str([v for _, v in order].index(uuid)))
                log = root/'logs'/('holdout_%s_%s_%s.log' % (action, group, time.strftime('%Y%m%d_%H%M%S')))
                args = [sys.executable, '-uB', str(SCRIPTS / 'holdout_evaluate.py'), action, '--group', group]
                with log.open('x') as stream:
                    proc = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
                    state.write_text(json.dumps(dict(group=group, action=action, pid=proc.pid, log=str(log), cpu='0-5')))
                    code = proc.wait()
                if code or not (out/result).exists():
                    state.write_text(json.dumps(dict(group=group, action='failed', code=code, log=str(log))))
                    raise RuntimeError('Holdout stage failed; inspect '+str(log))
        state.write_text(json.dumps(dict(status='four_groups_complete', cpu='0-5')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', choices=('2', '3', '4', '5'), default='2')
    main(parser.parse_args().gpu)
