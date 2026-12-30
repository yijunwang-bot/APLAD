"""CPU-only timing of native input preparation; never calls a model or optimizer."""
import cProfile
import io
import os
from pathlib import Path
import pstats
import time

import experiment as ex
from mmcv import Config
from mmdet3d.datasets import build_dataset
from mmdet.apis import set_random_seed
from projects.mmdet3d_plugin.datasets.samplers.sampler import build_sampler


def main():
    os.sched_setaffinity(0, range(10))
    import cv2
    import torch
    assert not torch.cuda.is_available()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    set_random_seed(42)
    root = Path('activead_native_attempt_20261229')
    cfg = Config.fromfile(str(root/'train/native_config.py'))
    start = time.perf_counter()
    ds = build_dataset(cfg.data.train)
    construction_s = time.perf_counter()-start
    sampler = build_sampler(cfg.data.shuffler_sampler, dict(
        dataset=ds, samples_per_gpu=1, num_replicas=4, rank=0, seed=42))
    sampler.set_epoch(0)
    profiler, rows = cProfile.Profile(), []
    for index in list(sampler)[:2]:
        start = time.perf_counter()
        batch = profiler.runcall(ds.__getitem__, index)
        seconds = time.perf_counter()-start
        metadata = batch['img_metas'].data
        actual = metadata[max(metadata)]['sample_idx']
        row = dict(requested_index=index, requested_token=ds.data_infos[index]['token'],
                   returned_token=actual, seconds=seconds)
        rows.append(row)
        print('INPUT_TIMING', row, flush=True)
    report = dict(test_only=True, model_calls=0, optimizer_updates=0,
                  dataset_construction_seconds=construction_s, samples=rows,
                  limitation='Separate CPU-only process; does not profile live training or GPU work')
    destination = root/'diagnostics/input_preparation_profile.json'
    assert not destination.exists(), 'Do not overwrite an earlier measurement'
    ex.write(destination, report)
    profiler.dump_stats(str(destination.with_suffix('.pstats')))
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(25)
    print(stream.getvalue(), flush=True)
    print('NATIVE_INPUT_PROFILE_DONE', report, flush=True)


if __name__ == '__main__':
    main()
