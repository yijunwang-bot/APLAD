"""Evaluate the frozen native attempt, without partial-label training hooks."""
import argparse
import fcntl
import os
from pathlib import Path

import experiment as ex
from paths import VAD
from mmcv import Config


ROOT = Path('activead_native_attempt_20261229')


def prepare():
    cfg_path = ROOT/'train/native_config.py'
    cfg = Config.fromfile(str(cfg_path))
    assert cfg.runner.max_epochs == cfg.total_epochs == 20
    assert cfg.model.pts_bbox_head.tot_epoch == 20
    assert cfg.data.samples_per_gpu == 1
    assert cfg.optimizer.lr == 0.0002 and cfg.optimizer.weight_decay == 0.01
    train, val = ex.manifest('m0'), ex.manifest('val')
    assert set(train['scenes']).isdisjoint(val['scenes'])
    assert len(train['scenes']) == 70 and len(val['scenes']) == 150
    sampler_audit = ex.read(ROOT/'sampler_source_audit.json')
    assert sampler_audit['config_sha'] == ex.digest(cfg_path)
    assert sampler_audit['training_sha'] == train['audit']['sha256']
    assert sampler_audit['per_rank_steps'] == [704]*4
    for name, digest in sampler_audit['checked_sources'].items():
        assert ex.digest(VAD/name) == digest
    from projects.mmdet3d_plugin.VAD.VAD_head import VADHead
    assert VADHead.loss.__module__ == 'projects.mmdet3d_plugin.VAD.VAD_head'
    cfg.model.pretrained = None
    cfg.data.test.data_root = 'data/nuscenes/'
    cfg.data.test.ann_file = 'inputs/val/train.pkl'
    cfg.data.test.map_ann_file = 'inputs/val/map_gt.json'
    cfg.data.test.test_mode = True
    cfg.data.test.pop('samples_per_gpu', None)
    ds = ex.dataset_for('val', cfg, val)
    provenance = dict(config_sha=ex.digest(cfg_path),
                      training_sha=train['audit']['sha256'],
                      validation_sha=val['audit']['sha256'],
                      validation_manifest_sha=ex.digest(ex.INPUTS/'val.json'),
                      train_scenes=70, validation_scenes=150, validation_frames=len(ds),
                      checkpoint_epoch=20, batch=1, sequential=True,
                      aggregation='Native VAD cumulative 1/2/3s; only future-valid frames',
                      collision_device_compatibility='Native formula on CPU tensors',
                      native_loss_module=VADHead.loss.__module__)
    return cfg, ds, provenance


def main(args):
    os.sched_setaffinity(0, range(10))
    ex.setup()
    cfg, ds, provenance = prepare()
    import evaluate
    provenance['map_sha'] = evaluate.map_ground_truth(ds)
    if args.action == 'preflight':
        path = ROOT/'evaluation_preflight.json'
        if path.exists():
            assert ex.read(path) == provenance
        else:
            ex.write(path, provenance)
        print('NATIVE_EVALUATION_PREFLIGHT_DONE', provenance, flush=True)
        return
    ckpt = ROOT/'train/epoch_20.pth'
    import torch
    meta = torch.load(str(ckpt), map_location='cpu')['meta']
    assert meta['epoch'] == 20
    assert meta['iter'] == ex.read(ROOT/'sampler_source_audit.json')['expected_optimizer_updates']
    out = ROOT/'eval_epoch20'
    out.mkdir(exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance.update(checkpoint_sha=ex.digest(ckpt), optimizer_updates=meta['iter'])
        audit = out/'protocol.json'
        if audit.exists():
            assert ex.read(audit) == provenance
        else:
            ex.write(audit, provenance)
        if args.action == 'infer':
            assert torch.cuda.is_available(), 'No unplanned full CPU inference'
            assert not (out/'inference.json').exists(), 'Do not overwrite finished results'
            evaluate.infer(cfg, ds, ckpt, out, False)
        else:
            assert not (out/'summary.json').exists(), 'Do not overwrite finished results'
            evaluate.score(ds, ckpt, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('preflight', 'infer', 'score'))
    main(parser.parse_args())
