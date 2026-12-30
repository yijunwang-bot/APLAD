"""Validate native checkpoint metadata and tensors on CPU, without training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def inspect_document(document, epoch, updates):
    import torch
    meta = document['meta']
    assert (meta['epoch'], meta['iter']) == (epoch, updates), 'Incomplete checkpoint epoch/step'
    model = document['state_dict']
    assert model and all(torch.is_tensor(t) for t in model.values())
    assert all(not t.is_cuda and torch.isfinite(t).all() for t in model.values()), 'Invalid model tensors'
    optimizer = document['optimizer']
    groups, states = optimizer['param_groups'], optimizer['state']
    identifiers = [i for group in groups for i in group['params']]
    assert states and len(identifiers) == len(set(identifiers))
    assert set(states).issubset(identifiers)
    steps = []
    for state in states.values():
        assert {'step', 'exp_avg', 'exp_avg_sq'} <= set(state), 'Expected native AdamW state'
        assert all(not value.is_cuda and torch.isfinite(value).all()
                   for value in state.values() if torch.is_tensor(value)), 'Invalid optimizer tensors'
        assert state['exp_avg'].shape == state['exp_avg_sq'].shape
        step = float(state['step'])
        assert math.isfinite(step) and step.is_integer() and 0 < step <= updates
        steps.append(step)
    assert max(steps) == updates, 'Optimizer has not reached the checkpoint step'
    return dict(epoch=epoch, iteration=updates, model_tensors=len(model),
                model_elements=sum(t.numel() for t in model.values()),
                optimizer_states=len(states), optimizer_groups=len(groups),
                optimizer_parameters=len(identifiers), optimizer_step_min=min(steps),
                optimizer_step_max=max(steps), model_and_optimizer_finite=True,
                root_keys=sorted(document), meta_keys=sorted(meta),
                explicit_rng_snapshot_keys=[k for k in ('rng_state', 'rng_states', 'random_state') if k in document],
                exact_resume_certified=False, model_calls=0, optimizer_updates_performed=0)


def main(epoch):
    from paths import VAD
    os.sched_setaffinity(0, range(10))
    import torch
    assert not torch.cuda.is_available(), 'Checkpoint validation is CPU-only'
    torch.set_num_threads(1)
    root = Path('activead_native_attempt_20261229')
    audit = json.loads((root/'sampler_source_audit.json').read_text())
    assert audit['per_rank_steps'] == [704]*4
    assert digest(root/'train/native_config.py') == audit['config_sha']
    assert digest(Path('inputs/m0/train.pkl')) == audit['training_sha']
    for name, checksum in audit['checked_sources'].items():
        assert digest(VAD/name) == checksum
    checkpoint = root/'train'/('epoch_%d.pth' % epoch)
    document = torch.load(str(checkpoint), map_location='cpu')
    assert document['meta']['seed'] == 42
    report = inspect_document(document, epoch, epoch*audit['per_rank_steps'][0])
    report.update(checkpoint=str(checkpoint), checkpoint_bytes=checkpoint.stat().st_size,
                  checkpoint_sha=digest(checkpoint), config_sha=audit['config_sha'],
                  training_sha=audit['training_sha'])
    ledger = root/'checkpoint_archive.json'
    if ledger.exists():
        entry = json.loads(ledger.read_text()).get(checkpoint.name)
        if entry:
            assert entry['sha256'] == report['checkpoint_sha']
    output = root/('checkpoint_check_%02d.json' % epoch)
    if output.exists():
        assert json.loads(output.read_text()) == report
    else:
        output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print('NATIVE_CHECKPOINT_VERIFIED', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, choices=range(1, 21), required=True)
    main(parser.parse_args().epoch)
