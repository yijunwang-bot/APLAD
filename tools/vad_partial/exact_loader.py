"""Use VAD's single-sample training order without padding the final batch."""

from functools import partial

from mmcv.parallel import collate
from torch.utils.data import DataLoader

from projects.mmdet3d_plugin.datasets.builder import worker_init_fn
from projects.mmdet3d_plugin.datasets.samplers.group_sampler import DistributedGroupSampler


def _collate_on_one_gpu(batch):
    return collate(batch, samples_per_gpu=len(batch))


def build(dataset, batch_size, workers):
    # Upstream sample order, without either replica or batch padding.
    sampler = DistributedGroupSampler(dataset, samples_per_gpu=1, num_replicas=1,
                                      rank=0, seed=42)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False,
                      num_workers=workers, prefetch_factor=1 if workers else None,
                      collate_fn=_collate_on_one_gpu,
                      worker_init_fn=partial(worker_init_fn, num_workers=workers, rank=0, seed=42))
