"""Separate 20-epoch ActiveAD initialization reproduction; never reuse old runs."""
import argparse
import fcntl
import os
from pathlib import Path

import experiment as ex


OUT = Path('activead_coldstart_20ep_20261225')


def main(args):
    global OUT
    if args.probe_steps:
        OUT = OUT/'probe_batch8'
    ex.setup()
    spec = ex.manifest('m0')
    selection = ex.read(ex.INPUTS/'selection.json')
    assert set(selection['m0']) == set(spec['scenes']) and len(spec['scenes']) == 70
    assert selection['strategy']['gamma'] == 0.5
    assert selection['strategy']['command_threshold'] == 4
    holdout = ex.INPUTS/'holdout_log_disjoint_20261225.json'
    if holdout.exists():
        assert set(spec['scenes']).isdisjoint(ex.read(holdout)['scenes'])
    cfg = ex.config('m0')
    cfg.model.pts_bbox_head.tot_epoch = cfg.total_epochs = cfg.runner.max_epochs = 20
    cfg.optimizer.lr = 0.0002
    assert cfg.optimizer.weight_decay == 0.01
    protocol = dict(group='activead_ego_diversity_10pct', task='full', batch=8,
                    epochs=20, seed=42, lr=0.0002, input_sha=spec['audit']['sha256'],
                    manifest=ex.digest(ex.INPUTS/'m0.json'), parent=ex.INITIAL,
                    selection_sha=ex.digest(ex.INPUTS/'selection.json'),
                    reproduction='method/protocol; author scene IDs unavailable', workers=args.workers)
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/'protocol.json').exists():
            assert ex.read(OUT/'protocol.json') == protocol
        ex.write(OUT/'protocol.json', protocol)
        cfg.dump(str(OUT/'config.py'))
        if args.check_only:
            print('CONFIG_VERIFIED', protocol, flush=True)
            return
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Use an explicitly authorized idle GPU; CPU training not started')
        import train as shared
        import gates
        import supervision
        import batch_attention
        import exact_loader
        import io_cache
        from mmcv.parallel import MMDataParallel
        from mmcv.runner import EpochBasedRunner, build_optimizer
        from mmdet.utils import get_root_logger
        ex.EPOCHS = (5, 10, 20)
        os.environ['TRACE_PATH'] = str(OUT/'active.jsonl')
        gates.install_inputs('full', spec)
        supervision.install('full', spec)
        batch_attention.install()
        if (ex.INPUTS/'m0/image_cache/index.json').exists():
            io_cache.install(ex.INPUTS/'m0')
        ds = ex.dataset_for('m0', cfg, spec)
        loader = exact_loader.build(ds, 8, args.workers)
        model = MMDataParallel(ex.model_for(cfg, None).cuda(), device_ids=[0])
        optimizer = build_optimizer(model, cfg.optimizer)
        runner = EpochBasedRunner(model=model, optimizer=optimizer,
                                  work_dir=str(OUT.resolve()), logger=get_root_logger(),
                                  max_epochs=20, meta=dict(protocol=protocol))
        runner.register_training_hooks(cfg.lr_config, cfg.optimizer_config, None,
                                       dict(interval=10, hooks=[dict(type='TextLoggerHook')]))
        runner.register_hook(shared.Audit(OUT, protocol, spec, args.probe_steps), priority='LOWEST')
        if (OUT/'resume.pth').exists():
            runner.resume(str(OUT/'resume.pth'))
            assert runner.meta['protocol'] == protocol
        runner.run([loader], [('train', 1)])
        assert ex.read(OUT/'progress.json')['epoch'] == 20
        print('COLDSTART_TRAIN_DONE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--probe-steps', type=int, default=0)
    main(parser.parse_args())
