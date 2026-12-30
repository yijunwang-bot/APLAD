"""Real VAD diagnostics only: no optimizer.step and no trained weights produced."""
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile

import experiment as ex
import numpy as np
import torch
from aplad.partial.training import TrainingPlan
import partial_v2 as adapter
import partial_v2_runtime as runtime
from supervision import _planning
from verify import unwrap


def clone(pred):
    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in pred.items()}


def main():
    ex.setup()
    torch.set_num_threads(4)
    assert not torch.cuda.is_available()
    root = Path('checks/partial_v2_real')
    root.mkdir(parents=True, exist_ok=True)
    sources = [Path('projects/mmdet3d_plugin/VAD/VAD_head.py')]
    before = {str(p): ex.digest(p) for p in sources}
    cfg = ex.config('m0')
    spec = ex.manifest('m0')
    ds = ex.dataset_for('m0', cfg, spec)
    rows = []
    for i, info in enumerate(ds.data_infos):
        if info['frame_idx'] >= 4:
            row = ds[i]
            if len(row['gt_labels_3d'].data) and len(row['map_gt_labels_3d'].data):
                rows.append(row)
                break
    assert rows
    data = unwrap(rows)
    model = ex.model_for(cfg, ex.PARENT)
    model.eval()
    model.use_grid_mask = False
    head = model.pts_bbox_head
    original = head.loss
    img = data['img'][:, -1]
    meta = [m[data['img'].size(1)-1] for m in data['img_metas']]
    features = model.extract_feat(img=img, img_metas=meta)
    pred = head(features, meta, None, ego_his_trajs=data['ego_his_trajs'],
                ego_lcf_feat=data['ego_lcf_feat'])
    token = meta[0]['sample_idx']
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names, params = zip(*parameters)
    result = {'source_before': before, 'token': token, 'cases': {}, 'optimizer_updates': 0}
    state = {n: p.detach().clone() for n, p in model.state_dict().items()}

    def gradient(terms):
        grads = torch.autograd.grad(sum(terms.values()), params, retain_graph=True, allow_unused=True)
        assert all(g is None or torch.isfinite(g).all() for g in grads)
        return [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]

    rng = np.random.get_state()
    native = original(data['gt_bboxes_3d'], data['gt_labels_3d'], data['map_gt_bboxes_3d'],
        data['map_gt_labels_3d'], clone(pred), data['ego_fut_trajs'], data['ego_fut_masks'],
        data['ego_fut_cmd'], data['gt_attr_labels'])
    native = {k: v for k, v in native.items() if k not in ('loss_traj', 'loss_traj_cls')}
    reference_grad = gradient(native)
    plan = TrainingPlan.build([token], [], [(token, 'D'), (token, 'M')], ex.digest(ex.PARENT))
    np.random.set_state(rng)
    actual, audit = adapter.losses(head, plan, [token], clone(pred), data['gt_bboxes_3d'],
        data['gt_labels_3d'], data['map_gt_bboxes_3d'], data['map_gt_labels_3d'],
        data['ego_fut_trajs'], data['ego_fut_masks'], data['ego_fut_cmd'], _planning)
    assert native.keys() == actual.keys()
    for k in native:
        torch.testing.assert_close(actual[k], native[k], atol=1e-5, rtol=1e-5)
    actual_grad = gradient(actual)
    maximum = max((a-b).abs().max().item() for a, b in zip(actual_grad, reference_grad))
    for a, b in zip(actual_grad, reference_grad):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    result['cases']['all_DM'] = dict(losses=len(actual), parameter_tensors=len(params), max_gradient_diff=maximum)

    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError('Hidden label access: ' + name)

    for task in ('D', 'M', ''):
        partial = TrainingPlan.build([token], [], [(token, t) for t in task], plan.parent)
        np.random.set_state(rng)
        terms, audit = adapter.losses(head, partial, [token], clone(pred),
            data['gt_bboxes_3d'] if 'D' in task else [Forbidden()],
            data['gt_labels_3d'] if 'D' in task else [Forbidden()],
            data['map_gt_bboxes_3d'] if 'M' in task else [Forbidden()],
            data['map_gt_labels_3d'] if 'M' in task else [Forbidden()],
            data['ego_fut_trajs'], data['ego_fut_masks'], data['ego_fut_cmd'], _planning)
        expected = {k: v for k, v in native.items() if k.startswith('loss_plan') or
                    ('D' in task and 'map' not in k and not k.startswith('loss_plan')) or
                    ('M' in task and 'map' in k)}
        assert expected.keys() == terms.keys()
        for k in terms:
            torch.testing.assert_close(terms[k], expected[k], atol=1e-5, rtol=1e-5)
        ga, gb = gradient(terms), gradient(expected)
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        result['cases'][task or 'P'] = dict(audit=audit, losses=len(terms),
            max_gradient_diff=max((a-b).abs().max().item() for a, b in zip(ga, gb)))

    # Loss-level stress batch: repeat a real prediction graph, with unequal GT counts.
    # This tests normalization, not the model's multi-image attention implementation.
    from supervision import DECODER_RESULTS
    batch_pred = {k: torch.cat([v, v], dim=1 if k in DECODER_RESULTS else 0)
                  if k in DECODER_RESULTS or k == 'ego_fut_preds' else v for k, v in pred.items()}
    box = data['gt_bboxes_3d'][0]
    bb = [box, box.new_box(box.tensor.repeat(2, 1))]
    ll = [data['gt_labels_3d'][0], data['gt_labels_3d'][0].repeat(2)]
    mm = data['map_gt_bboxes_3d'] * 2
    ml = data['map_gt_labels_3d'] * 2
    aa = [data['gt_attr_labels'][0], data['gt_attr_labels'][0].repeat(2, 1)]
    eg, em, ec = [data[k].repeat(2, *([1]*(data[k].dim()-1)))
                  for k in ('ego_fut_trajs', 'ego_fut_masks', 'ego_fut_cmd')]

    def baseline(pr, bx, lab, mp, map_lab, ego, mask, cmd, attr):
        np.random.set_state(rng)
        return {k: v for k, v in original(bx, lab, mp, map_lab, clone(pr), ego, mask, cmd, attr).items()
                if k not in ('loss_traj', 'loss_traj_cls')}

    batch_native = baseline(batch_pred, bb, ll, mm, ml, eg, em, ec, aa)
    for mixed in (False, True):
        tokens = [token, token + ':normalization-probe']
        rights = [(tokens[0], 'D'), (tokens[1], 'M')] if mixed else [(t, k) for t in tokens for k in 'DM']
        bp = TrainingPlan.build(tokens, [], rights, plan.parent)
        expected = batch_native
        if mixed:
            expected = {k: v for k, v in batch_native.items() if k.startswith('loss_plan')}
            for idx, task in enumerate('DM'):
                subpred = {k: v[:, idx:idx+1] if k in DECODER_RESULTS else
                           v[idx:idx+1] if k == 'ego_fut_preds' else v for k, v in batch_pred.items()}
                native_sub = baseline(subpred, [bb[idx]], [ll[idx]], [mm[idx]], [ml[idx]],
                                      eg[idx:idx+1], em[idx:idx+1], ec[idx:idx+1], [aa[idx]])
                expected.update({k: v for k, v in native_sub.items() if
                    ('map' in k if task == 'M' else 'map' not in k and not k.startswith('loss_plan'))})
        np.random.set_state(rng)
        actual, audit = adapter.losses(head, bp, tokens, clone(batch_pred),
            [bb[0], Forbidden()] if mixed else bb,
            [ll[0], Forbidden()] if mixed else ll,
            [Forbidden(), mm[1]] if mixed else mm,
            [Forbidden(), ml[1]] if mixed else ml, eg, em, ec, _planning)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], atol=1e-5, rtol=1e-5)
        ga, gb = gradient(actual), gradient(expected)
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        result['cases']['batch2_mixed' if mixed else 'batch2_DM'] = dict(
            object_counts=[len(x) for x in ll], audit=audit,
            max_gradient_diff=max((a-b).abs().max().item() for a, b in zip(ga, gb)))

    adapter.install_head(TrainingPlan.build([token], [], [(token, 'D')], plan.parent), lambda audit: None)
    empty_terms = head.loss([box.new_box(box.tensor[:0])], [ll[0][:0]], [None], [None],
        clone(pred), data['ego_fut_trajs'], data['ego_fut_masks'], data['ego_fut_cmd'],
        [aa[0][:0]], img_metas=meta)
    assert torch.isfinite(sum(empty_terms.values())) and empty_terms['loss_cls'] > 0
    gradient(empty_terms)
    result['cases']['annotated_empty_D'] = dict(classification=float(empty_terms['loss_cls']), finite_gradients=True)
    empty_map_terms, empty_map_audit = adapter.losses(head,
        TrainingPlan.build([token], [], [(token, 'M')], plan.parent), [token], clone(pred),
        [Forbidden()], [Forbidden()], [Forbidden()], [torch.empty(0, dtype=torch.long)],
        data['ego_fut_trajs'], data['ego_fut_masks'], data['ego_fut_cmd'], _planning)
    assert torch.isfinite(sum(empty_map_terms.values())) and empty_map_terms['loss_map_cls'] > 0
    gradient(empty_map_terms)
    result['cases']['annotated_empty_M'] = dict(classification=float(empty_map_terms['loss_map_cls']), finite_gradients=True)

    ex.write(root/'losses.json', result)
    optimizer = torch.optim.AdamW(params, lr=0.0002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20)
    policy = runtime.protocol(plan, ex.PARENT, {'epochs': 20, 'batch': 1})
    with tempfile.TemporaryDirectory(dir=str(root)) as tmp:
        path = Path(tmp)/'resume.pth'
        runtime.save_checkpoint(path, model, optimizer, scheduler, policy, 0, 0)
        counters = runtime.resume(path, model, optimizer, scheduler, policy)
        assert counters == (0, 0)
        try:
            runtime.resume(path, model, optimizer, scheduler, dict(policy, parent='wrong'))
        except ValueError:
            pass
        else:
            raise AssertionError('Mismatched resume was accepted')
    assert all(torch.equal(state[n], p) for n, p in model.state_dict().items())
    assert {str(p): ex.digest(p) for p in sources} == before
    result.update(checkpoint_roundtrip=True, source_unchanged=True, state_unchanged=True)
    ex.write(root/'result.json', result)
    print('PARTIAL_V2_REAL_DONE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
