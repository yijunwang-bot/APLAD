"""Evaluate the fixed ActiveAD cold-start checkpoint on the official validation set."""
import fcntl
import os
from pathlib import Path

import experiment as ex
import evaluate as ev


ROOT = Path('activead_coldstart_20ep_20261225')
CHECKPOINT_SHA = 'd9da9b24aca0d6b4189decea2119b1ffd36715c73b65292b5b9d1c14cffee7ba'


def main():
    affinity = sorted(os.sched_getaffinity(0))
    assert 0 < len(affinity) <= 10, affinity
    ex.setup()
    ckpt = ROOT / 'epoch_20.pth'
    assert ex.digest(ckpt) == CHECKPOINT_SHA
    assert ex.read(ROOT / 'audit_20.json')['sha256'] == CHECKPOINT_SHA
    protocol = ex.read(ROOT / 'protocol.json')
    assert protocol['epochs'] == 20 and protocol['task'] == 'full'
    spec, train = ex.manifest('val'), ex.manifest('m0')
    assert len(spec['scenes']) == 150
    assert set(spec['scenes']).isdisjoint(train['scenes'])
    assert set(spec['samples']).isdisjoint(train['samples'])
    assert protocol['input_sha'] == train['audit']['sha256']
    cfg = ex.config('val')
    cfg.model.pts_bbox_head.tot_epoch = cfg.total_epochs = cfg.runner.max_epochs = 20
    out = ROOT / 'eval' / 'official_val_150' / '20'
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ds = ex.dataset_for('val', cfg, spec)
        ex.write(out / 'evaluation_protocol.json', dict(
            checkpoint_sha=CHECKPOINT_SHA, epoch=20, validation_scenes=150,
            expected_frames=6019, expected_valid_frames=5119,
            train_manifest_sha=ex.digest(ex.INPUTS / 'm0.json'),
            val_manifest_sha=ex.digest(ex.INPUTS / 'val.json'),
            cpu_affinity=affinity, training=False))
        if not (out / 'inference.json').exists():
            ev.infer(cfg, ds, ckpt, out, False, allow_cpu=True)
        ev.score(ds, ckpt, out)
        print('COLDSTART_VALIDATION_DONE', flush=True)


if __name__ == '__main__':
    main()
