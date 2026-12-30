"""Real trainval input-policy test. Never builds a model or optimizer."""
from pathlib import Path
import numpy as np
import torch
import experiment as ex
import partial_v2
from aplad.partial.training import TrainingPlan
from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import VADCustomNuScenesDataset as Dataset


def main():
    ex.setup()
    torch.set_num_threads(2)
    a, b = ex.manifest('m0'), ex.manifest('update')
    cfg = ex.config('m0')
    first = ex.dataset_for('m0', cfg, a)
    second = ex.dataset_for('update', ex.config('update'), b)
    pool = [r['token'] for ds in (first, second) for r in ds.data_infos]
    history = [(t, k) for t in pool[:len(first)] for k in ('D', 'M')]
    current = {r['token']: ('', 'D', 'M', 'DM')[i % 4] for i, r in enumerate(second.data_infos)}
    base = TrainingPlan.build(pool, history, [], ex.digest(ex.PARENT))
    plan = TrainingPlan.build(pool, history, [(t, k) for t, tasks in current.items() for k in tasks], base.parent, base)
    native = Dataset.load_annotations

    def poisoned(self, path):
        rows = native(self, path)
        for row in rows:
            if 'D' not in plan.tasks(row['token']):
                row['gt_boxes'][:] = np.nan
                row['gt_velocity'][:] = np.nan
            # Motion is never public in this protocol, including historical D/M.
            for key in ('gt_agent_fut_trajs', 'gt_agent_fut_masks'):
                row[key][:] = np.nan
        return rows

    Dataset.load_annotations = poisoned
    partial_v2.install_inputs(plan, ['inputs/m0/train.pkl', 'inputs/update/train.pkl'])
    combined = dict(samples={**a['samples'], **b['samples']})
    ds = ex.dataset_for('m0', cfg, combined)
    assert len(ds) == 5613
    assert all(plan.tasks(t) == {'D', 'M'} for t in pool[:2813])
    covered = {}
    for i, row in enumerate(ds.data_infos):
        task = current.get(row['token'])
        if task is None or task in covered or row['frame_idx'] < 4:
            continue
        sample = ds[i]
        target = sample['gt_bboxes_3d'].data.tensor
        assert ('D' in task) or len(target) == 0
        assert torch.isfinite(target).all()
        assert (sample['map_gt_bboxes_3d'].data is not None) == ('M' in task)
        assert torch.isfinite(sample['gt_attr_labels'].data).all()
        covered[task or 'P'] = row['token']
        if len(covered) == 4:
            break
    assert len(covered) == 4
    from partial_v2_start import prepare
    checked_plan, checked_protocol = prepare(dict(pool=list(plan.pool), history=list(base.purchased),
        purchases=[(t, k) for t, tasks in current.items() for k in tasks], parent=plan.parent,
        checkpoint=str(ex.PARENT), annotation_files=['inputs/m0/train.pkl', 'inputs/update/train.pkl'],
        config=dict(batch=2, epochs=20)))
    assert checked_plan == plan and checked_protocol['parent'] == plan.parent
    out = Path('checks/partial_v2_real')
    out.mkdir(parents=True, exist_ok=True)
    ex.write(out/'inputs.json', dict(frames=len(ds), historical=2813, candidates=2800,
        permissions=covered, hidden_nan_removed_before_pipeline=True, optimizer_updates=0,
        startup_preflight=True, common_M0=plan.parent))
    print('PARTIAL_V2_INPUTS_DONE', covered, flush=True)


if __name__ == '__main__':
    main()
