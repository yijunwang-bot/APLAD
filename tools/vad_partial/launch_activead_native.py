"""Launch the isolated upstream VAD attempt with a shared ten-core CPU affinity."""
import json
import ctypes
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import uuid
from paths import PYTHONPATH, VAD


def main():
    os.sched_setaffinity(0, range(10))
    if '--worker' in sys.argv:
        sys.argv.remove('--worker')
        import experiment  # Legacy points-in-boxes import alias only.
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        rank = int(os.environ['LOCAL_RANK'])
        assert torch.cuda.device_count() == 4
        driver = ctypes.CDLL('libcuda.so.1')
        device, raw = ctypes.c_int(), ctypes.create_string_buffer(16)
        assert driver.cuInit(0) == 0
        assert driver.cuDeviceGet(ctypes.byref(device), rank) == 0
        assert driver.cuDeviceGetUuid(raw, device) == 0
        actual = 'GPU-' + str(uuid.UUID(bytes=raw.raw))
        assert actual == os.environ['EXPECTED_GPU_UUIDS'].split(',')[rank]
        print('Native worker GPU verified', rank, actual, flush=True)
        runpy.run_path(str(VAD / 'tools/train.py'), run_name='__main__')
        return
    if sys.argv[1:] not in (['--launch'], ['--launch', '2'], ['--launch', '3']):
        raise SystemExit('Use --launch after preparing the native configuration')
    attempt = sys.argv[2].zfill(2) if len(sys.argv) == 3 else '01'
    root = Path('activead_native_attempt_20261229')
    protocol = json.loads((root/'protocol.json').read_text())
    audit = json.loads((root/'sampler_source_audit.json').read_text())
    from native_checkpoint import digest
    if any(digest(path) != audit['config_sha'] for path in
           (root/'native_config.py', root/'train/native_config.py')):
        raise ValueError('Native configuration differs from the audited one')
    if digest(Path('inputs/m0/train.pkl')) != audit['training_sha']:
        raise ValueError('Training inputs differ from the audited ones')
    if any(digest(VAD/name) != sha for name, sha in audit['checked_sources'].items()):
        raise ValueError('VAD sources differ from the audited ones')
    assert protocol['optimizer_updates'] == 0
    receipt_path = root/('launch.json' if attempt == '01' else 'launch_'+attempt+'.json')
    assert not receipt_path.exists(), 'Inspect existing launch before retrying'
    if attempt != '01':
        for old in root.glob('launch*.json'):
            previous = json.loads(old.read_text())
            assert not Path('/proc').joinpath(str(previous['pid'])).exists()
        assert not list((root/'train').glob('*.pth'))
    gpu_ids = [2, 3, 4, 5]
    snapshots = []
    for _ in range(2):
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        rows = {int(p[0]): p for line in raw.splitlines() if (p := [s.strip() for s in line.split(',')])}
        for i in gpu_ids:
            assert '2080 Ti' in rows[i][2] and int(rows[i][3]) < 10 and int(rows[i][4]) == 0, rows[i]
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        assert not any(rows[i][1] in apps for i in gpu_ids), apps
        snapshots.append(dict(gpus=raw, processes=apps))
        time.sleep(3)
    env = os.environ.copy()
    pci = subprocess.check_output(['nvidia-smi', '--query-gpu=pci.bus_id,uuid', '--format=csv,noheader'], text=True)
    ordered = [p[1] for p in sorted([s.strip() for s in line.split(',')] for line in pci.splitlines())]
    expected = [rows[i][1] for i in gpu_ids]
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=','.join(str(ordered.index(v)) for v in expected),
               EXPECTED_GPU_UUIDS=','.join(expected),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=PYTHONPATH, PYTHONUNBUFFERED='1')
    command = [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node=4',
               '--master_addr=127.0.0.1', '--master_port=29629',
               str(Path(__file__).resolve()), '--worker', str(root/'native_config.py'),
               '--launcher', 'pytorch', '--seed', '42', '--no-validate']
    if attempt == '03':
        command += ['--cfg-options', 'data.workers_per_gpu=0']
    log_path = root/('console.log' if attempt == '01' else 'console_'+attempt+'.log')
    with log_path.open('xb') as stream:
        child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
    receipt = dict(pid=child.pid, command=command, gpu_ids=gpu_ids,
                   affinity=sorted(os.sched_getaffinity(0)), gpu_checks=snapshots,
                   executable=sys.executable, status='launched_not_yet_verified')
    receipt['log'] = str(log_path)
    receipt_path.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
