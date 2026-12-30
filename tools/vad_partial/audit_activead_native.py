"""Read-only audit of the native four-rank sampler and source provenance."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import experiment as ex
from paths import VAD
from mmcv import Config
from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.datasets.samplers.sampler import build_sampler


ROOT = Path('activead_native_attempt_20261229')
SOURCES = {
    'projects/configs/VAD/VAD_tiny_e2e.py': '04c3713e6fd2e4ba9cce071014d5d69af6e0adf0304de0d4d471dfac630ebe20',
    'projects/mmdet3d_plugin/VAD/VAD_head.py': '4e3c828125aeee521fe40756a422b5fb13410381c2dfd998ab26048f75b7f22f',
    'projects/mmdet3d_plugin/VAD/VAD.py': 'e50cb55c6894ea386168e5e91c0810dc427414d71f769d25182af8410d6b892e',
    'projects/mmdet3d_plugin/VAD/VAD_transformer.py': 'c10cca0867f49bb59d279be35b3e579ddf2fdd3716d710e9b0b6f0d30574fa18',
    'projects/mmdet3d_plugin/VAD/apis/mmdet_train.py': 'c81ac621a9e98b9a0581a43fd04d84ef7affd448b96e85512c75a9f003fd4c54',
}


def main():
    os.sched_setaffinity(0, range(10))
    import torch
    assert not torch.cuda.is_available(), 'Sampler/source audit is CPU only'
    torch.set_num_threads(1)
    cfg_path = ROOT/'train/native_config.py'
    cfg = Config.fromfile(str(cfg_path))
    ds = build_dataset(cfg.data.train)
    spec = ex.manifest('m0')
    assert len(ds) == 2813
    assert {r['token'] for r in ds.data_infos} == set(spec['samples'])
    rank_sizes, orders, counts = [], [], Counter()
    for rank in range(4):
        sampler = build_sampler(cfg.data.shuffler_sampler, dict(
            dataset=ds, samples_per_gpu=1, num_replicas=4, rank=rank, seed=42))
        sampler.set_epoch(0)
        indices = list(sampler)
        assert len(indices) == len(sampler)
        assert all(0 <= i < len(ds) for i in indices)
        assert sampler.__class__.__module__.endswith('group_sampler')
        counts.update(indices)
        rank_sizes.append(len(indices))
        orders.append(hashlib.sha256(json.dumps(indices).encode()).hexdigest())
    assert len(set(rank_sizes)) == 1
    assert set(counts) == set(range(len(ds)))
    sources = {name: ex.digest(VAD/name) for name in SOURCES}
    assert sources == SOURCES, 'Native source changed; inspect before evaluating'
    report = dict(config_sha=ex.digest(cfg_path), training_sha=spec['audit']['sha256'],
                  sampler=cfg.data.shuffler_sampler,
                  unique_indices=len(counts), sampled_indices=sum(counts.values()),
                  padding_samples=sum(counts.values())-len(counts),
                  repeated_tokens={ds.data_infos[i]['token']: n for i, n in counts.items() if n > 1},
                  per_rank_steps=rank_sizes, epoch0_index_order_sha=orders,
                  expected_optimizer_updates=rank_sizes[0]*20,
                  filter_empty_gt=cfg.data.train.get('filter_empty_gt', True),
                  limitation='Covers scheduled indices, not post-filter/resampled effective data',
                  reference_local_commit='1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8',
                  checked_sources=sources, optimizer_updates_performed=0)
    path = ROOT/'sampler_source_audit.json'
    if path.exists():
        assert ex.read(path) == report
    else:
        ex.write(path, report)
    print('NATIVE_SAMPLER_SOURCE_AUDIT_DONE', report, flush=True)


if __name__ == '__main__':
    main()
