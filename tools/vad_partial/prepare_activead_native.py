"""Freeze an upstream-only VAD-Tiny cold-start attempt; never starts training."""
from pathlib import Path
from paths import VAD

import experiment as ex  # Import/legacy-op compatibility only; no training hooks.
from mmcv import Config
from mmdet3d.datasets import build_dataset


def main():
    root = Path('activead_native_attempt_20261229')
    root.mkdir(exist_ok=False)
    cfg = Config.fromfile(str(VAD / 'projects/configs/VAD/VAD_tiny_e2e.py'))
    cfg.data.train.ann_file = 'inputs/m0/train.pkl'
    cfg.data.train.data_root = 'data/nuscenes/'
    cfg.model.pretrained = dict(img=str(ex.RESNET))
    cfg.model.pts_bbox_head.tot_epoch = cfg.total_epochs = cfg.runner.max_epochs = 20
    cfg.optimizer.lr = 0.0002
    assert cfg.optimizer.weight_decay == 0.01
    cfg.data.samples_per_gpu = 1
    cfg.data.workers_per_gpu = 1
    cfg.load_from = cfg.resume_from = None
    cfg.work_dir = str(root.resolve()/'train')
    assert ex.digest(ex.RESNET) == ex.INITIAL
    selected = ex.manifest('m0')
    validation = ex.manifest('val')
    assert set(selected['scenes']).isdisjoint(validation['scenes'])
    ds = build_dataset(cfg.data.train)
    assert len(ds.data_infos) == 2813
    assert {r['token'] for r in ds.data_infos} == set(selected['samples'])
    from projects.mmdet3d_plugin.VAD.VAD_head import VADHead
    assert VADHead.loss.__module__.endswith('VAD_head')
    protocol = dict(stage='native_upstream_preflight', epochs=20, lr=0.0002,
        weight_decay=0.01, per_gpu_batch=1, proposed_gpus=4, assumed_global_batch=4,
        batch_not_specified_by_paper=True, training_seed=42,
        train_frames=2813, train_scenes=70, val_scenes=150,
        train_sha=selected['audit']['sha256'], imagenet_sha=ex.INITIAL,
        loss_module=VADHead.loss.__module__,
        original_filter_empty_gt=cfg.data.train.get('filter_empty_gt', True),
        label_scope='full detection, static map, agent motion and planning supervision',
        no_custom_loss_or_attention_or_sampler_hooks=True,
        selection_limit='Existing 70 scenes isolate trainer change; not author scene-ID reproduction',
        status='preflight_only_not_training', optimizer_updates=0)
    if (root/'protocol.json').exists():
        assert ex.read(root/'protocol.json') == protocol
    (root/'train').mkdir()
    cfg.dump(str(root/'native_config.py'))
    cfg.dump(str(root/'train/native_config.py'))
    ex.write(root/'protocol.json', protocol)
    print('ACTIVEAD_NATIVE_PREFLIGHT_DONE', protocol, flush=True)


if __name__ == '__main__':
    main()
