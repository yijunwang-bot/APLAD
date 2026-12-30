"""Prepare and evaluate the frozen holdout without changing old validation data."""
import argparse
import importlib
from functools import partial
from pathlib import Path
import pickle
import sys

import experiment as ex

FROZEN = Path('inputs/holdout_log_disjoint_20261225.json')
FROZEN_SHA = '2469e31ed783229d3003c484e4348f88d1d8bb7a51e77efef576171da62d05f9'
ROOT = Path('holdout_log_disjoint_20261225')
WEIGHTS = dict(plan='4056c95dbba8ad5494a4920e0560d4624ea5adad80e670521f647f268e1a9514',
 full='2481fc9697f65c823b6978f51f80bc7f0e90bc23412b75000e3ae8a10d0ed731',
 det='67a05ddb541aca324f91473d556b6223ca0f3a81fee18949052c3c5e239dddb0',
 map='4e2aa9a44f2e2a606caa689f8d7dee498174b203cda1aeea6bc278ec515ba4b4',
 motion='798b99eccf822528e21d2c3cb044a050c087b4127bdce6173c7f5cbc33db8be8',
 random='23e1e0ca6fb8c454e427778a0bae8dc770f1ed3ed9f16cbc6347f42cb21a063c')


def frozen():
    assert ex.digest(FROZEN) == FROZEN_SHA
    spec = ex.read(FROZEN)
    assert len(spec['scenes']) == 96 and len(spec['samples']) == 3849
    for split in ('m0', 'update', 'val'):
        old = ex.read(Path('inputs')/(split+'.json'))
        assert set(spec['scenes']).isdisjoint(old['scenes'])
        assert set(spec['samples']).isdisjoint(old['samples'])
    return spec


def prepare(spec):
    import prepare as p
    from nuscenes.nuscenes import NuScenes
    p.OUT = ROOT/'inputs'
    (p.OUT/'by_scene').mkdir(parents=True, exist_ok=True)
    p.NUSC = NuScenes(version=p.VERSION, dataroot=str(p.DATA), verbose=True)
    p.GROUPED = p.group_samples(p.NUSC)
    p.BUS = p.SceneBus(dataroot='data')
    old_argv = sys.argv
    try:
        sys.argv = ['convert', 'nuscenes', '--out-dir', str(p.OUT)]
        p.CONVERTER = importlib.import_module('external.models.vad.tools.data_converter.vad_nuscenes_converter')
    finally:
        sys.argv = old_argv
    p.CONVERTER.mmcv.track_iter_progress = lambda x: x
    frames = []
    for i, token in enumerate(spec['scenes'], 1):
        p.convert_scene(token)
        name = p.NUSC.get('scene', token)['name']
        with (p.OUT/'by_scene'/(name+'.pkl')).open('rb') as stream:
            frames.extend(pickle.load(stream))
        print('PREPARED_SCENE', i, len(spec['scenes']), flush=True)
    assert len(frames) == 3849 and {r['token'] for r in frames} == set(spec['samples'])
    valid = sum(bool(r['fut_valid_flag']) for r in frames)
    assert valid == 3273
    for row in frames:
        if row['gt_velocity'].size == 0:
            row['gt_velocity'] = row['gt_velocity'].reshape(0, 2)
    dest = p.OUT/'val'
    dest.mkdir(exist_ok=True)
    p.write(dest/'train.pkl', dict(metadata={'version': p.VERSION}, infos=frames))
    ex.write(dest/'audit.json', dict(count=3849, valid=valid,
                                    sha256=ex.digest(dest/'train.pkl'), frozen_sha=FROZEN_SHA))
    print('HOLDOUT_PREPARE_OK', valid, flush=True)


def evaluate(args, spec):
    import evaluate as ev
    audit = ex.read(ROOT/'inputs/val/audit.json')
    assert audit['frozen_sha'] == FROZEN_SHA
    assert audit['sha256'] == ex.digest(ROOT/'inputs/val/train.pkl')
    ckpt = ex.RUNS/args.group/'epoch_50.pth'
    assert ex.digest(ckpt) == WEIGHTS[args.group]
    ex.INPUTS = ROOT/'inputs'
    cfg = ex.config('val')
    for part in ('val', 'test'):
        cfg.data[part].ann_file = str(ex.INPUTS/'val/train.pkl')
        cfg.data[part].map_ann_file = str(ex.INPUTS/'val/map_gt.json')
    ds = ex.dataset_for('val', cfg, spec)
    ev.summarize = partial(ev.summarize, expected_total=3849, expected_valid=3273)
    out = ROOT/'eval'/args.group/'50'
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'infer':
            ev.infer(cfg, ds, ckpt, out, False, args.allow_cpu)
        else:
            from unittest.mock import patch
            from projects.mmdet3d_plugin.datasets import vad_custom_nuscenes_eval as native_eval
            original_splits = native_eval.create_splits_scenes

            def holdout_splits():
                splits = dict(original_splits())
                splits['val'] = list(spec['names'])
                return splits

            # Scope native GT loading to this frozen set, not the official old val.
            with patch.object(native_eval, 'create_splits_scenes', holdout_splits):
                ev.score(ds, ckpt, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'infer', 'score'))
    parser.add_argument('--group', choices=tuple(WEIGHTS))
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if args.action != 'prepare' and not args.group:
        parser.error('--group is required for inference and scoring')
    ex.setup()
    spec = frozen()
    if args.action == 'prepare':
        prepare(spec)
    else:
        evaluate(args, spec)
