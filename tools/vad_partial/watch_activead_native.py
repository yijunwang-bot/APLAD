"""Observe this native run and evaluate once after a complete, successful finish."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from native_storage import archive_completed, evaluation_storage
from paths import PYTHONPATH, SCRIPTS


ROOT = Path('activead_native_attempt_20261229')
PROJECT = Path.cwd().resolve()
STORAGE = Path('/data8/miaomingze') / PROJECT.name / ROOT


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def progress(path):
    latest = None
    with path.open() as stream:
        for line in stream:
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            if row.get('mode') == 'train':
                assert math.isfinite(row['loss']) and math.isfinite(row['grad_norm'])
                latest = row
    return latest


def identity(pid):
    proc = Path('/proc')/str(pid)
    try:
        fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(start_ticks=fields[19], command=(proc/'cmdline').read_bytes().replace(b'\0', b' ').decode())
    except FileNotFoundError:
        return None


def completion_candidate(row, expected_steps, console):
    """Logs nominate a checkpoint; CPU metadata/tensor checks prove completion."""
    # The native logger ignores the final partial interval (700, not 704).
    last_logged_steps = expected_steps//100*100
    return bool(row and row.get('epoch') == 20 and row.get('iter') in (last_logged_steps, expected_steps)
                and 'Traceback (most recent call last)' not in console
                and 'ChildFailedError' not in console)


def watch():
    receipt = read(ROOT/'launch_03.json')
    target = identity(receipt['pid'])
    if target:
        assert 'torch.distributed.run' in target['command']
        assert 'launch_activead_native.py' in target['command']
        assert str(ROOT/'native_config.py') in target['command']
    logs = list((ROOT / 'train').glob('*.log.json'))
    if len(logs) != 1:
        raise RuntimeError('Require exactly one native training log before starting the watcher')
    log = logs[0]
    state_path = ROOT/'completion_watch.json'
    state = dict(training_pid=receipt['pid'], target_identity=target,
                 watcher_pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)))
    previous = None
    while target and identity(receipt['pid']) == target:
        if (ROOT/'STOP_AUTOMATIC_EVALUATION').exists():
            write(state_path, dict(state, status='cancelled_no_evaluation'))
            return
        row = progress(log)
        if row:
            archive_completed(ROOT, STORAGE, row['epoch']-1)
        state.update(status='waiting_for_current_training', latest_training=row,
                     checked_unix=time.time())
        write(state_path, state)
        marker = (row['epoch'], row['iter']) if row else None
        if marker != previous:
            print(json.dumps(state), flush=True)
            previous = marker
        time.sleep(60)
    if (ROOT/'STOP_AUTOMATIC_EVALUATION').exists():
        write(state_path, dict(state, status='cancelled_no_evaluation'))
        return
    ckpt = ROOT/'train/epoch_20.pth'
    audit = read(ROOT/'sampler_source_audit.json')
    final_row = progress(log)
    if not ckpt.exists() or not completion_candidate(final_row, audit['per_rank_steps'][0],
                                                   Path(receipt['log']).read_text()):
        write(state_path, dict(state, status='training_terminal_without_clean_epoch20_no_restart',
                               latest_training=final_row))
        return
    state.update(latest_training=final_row)
    import gpu_check
    env = dict(os.environ, PYTHONPATH=PYTHONPATH, CUDA_VISIBLE_DEVICES='',
               EXPECTED_GPU_UUID='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    stages = [('checkpoint', ROOT/'checkpoint_check_20.json'),
              ('infer', ROOT/'eval_epoch20/inference.json'),
              ('score', ROOT/'eval_epoch20/summary.json')]
    for action, output in stages:
        if output.exists() and action != 'checkpoint':
            raise RuntimeError('Existing evaluation result requires manual provenance inspection')
        if action == 'infer':
            archive_completed(ROOT, STORAGE, 20)
            evaluation_storage(ROOT, STORAGE)
            selected = next(((i, uuid) for i in ('2', '3', '4', '5')
                             if (uuid := gpu_check.available(i, evaluation=True))), None)
            if selected is None:
                write(state_path, dict(state, status='awaiting_idle_gpu_exited_without_reservation'))
                return
            index, uuid = selected
            order = sorted(gpu_check.query('gpu', 'pci.bus_id,uuid'))
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', EXPECTED_GPU_UUID=uuid,
                       CUDA_VISIBLE_DEVICES=str([v for _, v in order].index(uuid)))
            state.update(evaluation_gpu=index, evaluation_gpu_uuid=uuid)
        else:
            env.update(CUDA_VISIBLE_DEVICES='', EXPECTED_GPU_UUID='')
        if (ROOT/'STOP_AUTOMATIC_EVALUATION').exists():
            write(state_path, dict(state, status='cancelled_no_further_evaluation'))
            return
        log_path = ROOT/('native_'+action+'_'+time.strftime('%Y%m%d_%H%M%S')+'.log')
        command = [sys.executable, '-u', str(SCRIPTS / 'evaluate_activead_native.py'), action]
        if action == 'checkpoint':
            command = [sys.executable, '-u', str(SCRIPTS / 'native_checkpoint.py'), '--epoch', '20']
        with log_path.open('x') as stream:
            child = subprocess.Popen(command,
                                     env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            state.update(status='running_'+action, evaluation_pid=child.pid, evaluation_log=str(log_path))
            write(state_path, state)
            result = child.wait()
        if result or not output.exists():
            write(state_path, dict(state, status='failed_'+action, returncode=result))
            raise RuntimeError('Native evaluation failed; inspect '+str(log_path))
    write(state_path, dict(state, status='epoch20_evaluation_complete', completed_unix=time.time()))


def main(action, generation):
    if PROJECT.parent != Path('/data7/miaomingze') or os.environ.get('APLAD_VAD_NODE') != '5':
        raise ValueError('Use the server 5 launcher with a dedicated run directory')
    assert sys.executable == '/root/miniconda3/envs/runtime-hipad-env/bin/python'
    os.sched_setaffinity(0, range(10))
    if generation < 1:
        raise ValueError('Generation must be positive')
    if action == 'launch':
        suffix = '' if generation == 1 else '_%02d' % generation
        receipt = ROOT/('completion_watch_launch'+suffix+'.json')
        with (ROOT/'.completion_launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not receipt.exists(), 'Inspect previous watcher; do not duplicate it'
            for old in ROOT.glob('completion_watch_launch*.json'):
                previous = read(old)
                assert identity(previous['pid']) is None, 'Old watcher is still running'
            log = ROOT/('completion_watch'+suffix+'.log')
            with log.open('x') as stream:
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'watch'],
                                         stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            value = dict(pid=child.pid, cpu_affinity=sorted(os.sched_getaffinity(0)),
                         source=str(Path(__file__).resolve()), start_unix=time.time())
            write(receipt, value)
            print(json.dumps(value), flush=True)
    else:
        with (ROOT/'.completion_watch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            watch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('launch', 'watch'))
    parser.add_argument('--generation', type=int, default=1)
    args = parser.parse_args()
    main(args.action, args.generation)
