"""User-authorized two-lane continuation; never reserve or share an occupied GPU."""
import fcntl
import json
import os
from pathlib import Path
import time

import launch

ROOT = Path('/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213')
STATE = Path('checks/two_card_queue.json')
LANES = [('1', 'map', 27068, 'det'), ('6', 'motion', 27219, 'random')]


def identity(pid):
    try:
        return Path('/proc/%s/stat' % pid).read_text().split()[21]
    except FileNotFoundError:
        return None


def save(state):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(STATE)


def complete(group):
    p = Path('runs') / group / 'progress.json'
    return p.exists() and json.loads(p.read_text())['epoch'] == 50


def group_idle(group):
    with (Path('runs') / group / '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def main():
    assert Path.cwd() == ROOT == Path(__file__).resolve().parent
    with Path('checks/two_card_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if STATE.exists():
            state = json.loads(STATE.read_text())
        else:
            state = []
            for gpu, before, pid, after in LANES:
                start = identity(pid)
                assert start is not None
                assert Path('/proc/%s/cwd' % pid).resolve() == ROOT
                args = Path('/proc/%s/cmdline' % pid).read_bytes().split(b'\0')
                assert b'--group' in args and args[args.index(b'--group')+1] == before.encode()
                state.append(dict(gpu=gpu, before=before, pid=pid, start=start,
                                  after=after, status='waiting'))
            save(state)
        assert [(r['gpu'], r['before'], r['pid'], r['after']) for r in state] == LANES
        print('QUEUE_READY', state, flush=True)
        while any(r['status'] == 'waiting' for r in state):
            for row in state:
                if row['status'] != 'waiting':
                    continue
                if identity(row['pid']) == row['start']:
                    continue
                if not complete(row['before']):
                    row['status'] = 'predecessor_failed'
                    print('PREDECESSOR_INCOMPLETE', row, flush=True)
                    save(state)
                    continue
                if not group_idle(row['before']) or not group_idle(row['after']):
                    continue
                if complete(row['after']):
                    row['status'] = 'already_complete'
                    save(state)
                    continue
                if row['after'] == 'det':
                    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
                else:
                    os.environ.pop('PYTORCH_CUDA_ALLOC_CONF', None)
                try:
                    event = launch.spawn('queued_'+row['after'], row['gpu'],
                                         ['train.py', '--group', row['after'],
                                          '--batch', '5', '--workers', '8'])
                except SystemExit:
                    continue
                row.update(status='launched', event=event)
                save(state)
            if any(r['status'] == 'waiting' for r in state):
                time.sleep(60)
        print('QUEUE_FINISHED', state, flush=True)


if __name__ == '__main__':
    main()
