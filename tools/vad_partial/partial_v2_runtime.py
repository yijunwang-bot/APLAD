"""Validated startup and atomic epoch-boundary checkpoints; no training loop."""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def _pack(value):
    # PyTorch 1.13's restricted unpickler cannot read Python BINFLOAT opcodes.
    if type(value) is float:
        return ('partial_v2_float', repr(value))
    if isinstance(value, dict):
        return {k: _pack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_pack(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_pack(v) for v in value)
    return value


def _unpack(value):
    if isinstance(value, tuple) and len(value) == 2 and value[0] == 'partial_v2_float':
        return float(value[1])
    if isinstance(value, dict):
        return {k: _unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unpack(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_unpack(v) for v in value)
    return value


def protocol(plan, checkpoint, config):
    if len(os.sched_getaffinity(0)) > 10:
        raise RuntimeError('Constrain this process with taskset -c 0-9')
    path = Path(checkpoint)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != plan.parent:
        raise ValueError('Fresh rounds must load the registered common M0')
    return dict(parent=actual, pool=list(plan.pool), purchased=sorted(map(list, plan.purchased)),
                config=config, schema=2)


def save_checkpoint(path, model, optimizer, scheduler, policy, epoch, step):
    """Save at an epoch boundary; step is the cumulative completed update count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if epoch < 0 or step < 0:
        raise ValueError('Negative checkpoint counters')
    numpy_state = np.random.get_state()
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(), protocol=policy, epoch=epoch, step=step,
        python_rng=random.getstate(), numpy_rng=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if any(p.is_cuda for p in model.parameters()) else None)
    temporary = path.with_suffix('.pending')
    with temporary.open('wb') as stream:
        torch.save(_pack(payload), stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resume(path, model, optimizer, scheduler, expected):
    payload = _unpack(torch.load(str(path), map_location='cpu', weights_only=True))
    if payload['protocol'] != expected:
        raise ValueError('Checkpoint belongs to a different pool, purchase ledger, M0 or configuration')
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    random.setstate(payload['python_rng'])
    numpy_state = payload['numpy_rng']
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(payload['torch_rng'])
    if payload['cuda_rng'] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA RNG checkpoint cannot be silently resumed as CPU training')
        torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return payload['epoch'], payload['step']
