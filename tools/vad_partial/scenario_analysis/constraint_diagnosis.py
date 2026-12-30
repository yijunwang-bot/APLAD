"""Trace constraint gates on fixed outputs without training or weight updates."""
import copy
import argparse
import fcntl
import os
from pathlib import Path

import experiment as ex
import gates
import supervision
import torch
from verify import unwrap
from gradient_diagnosis import SHAS, OUT as GRAD, state_hash

OUT = Path('diagnostics/constraint_gates_20261227')


def constraints(head, pred, data, mode):
    ego = pred['ego_fut_preds'].detach().clone().requires_grad_(True)
    mapping = pred['map_all_cls_scores'][-1].sigmoid().detach().clone()
    agents = pred['all_cls_scores'][-1].sigmoid().detach().clone()
    if mode in ('no_confidence_gate', 'no_confidence_or_class_gate'):
        mapping[:] = 1
        agents = agents / agents.max(dim=-1, keepdim=True).values.clamp_min(1e-20)
    if mode in ('no_class_gate', 'no_confidence_or_class_gate'):
        maxima = agents.max(dim=-1).values.clone()
        agents.zero_()
        agents[..., 0] = maxima
    values = head.loss_planning(ego, data['ego_fut_trajs'].squeeze(1),
        data['ego_fut_masks'].squeeze(1).squeeze(1), data['ego_fut_cmd'].squeeze(1).squeeze(1),
        pred['map_all_pts_preds'][-1].detach(), mapping,
        pred['all_bbox_preds'][-1][..., :2].detach(),
        pred['all_traj_preds'][-1].detach().clone().reshape(1, -1, head.fut_mode, head.fut_ts, 2),
        agents, pred['all_traj_cls_scores'][-1].detach().reshape(1, -1, head.fut_mode).sigmoid())
    result = {}
    for key in ('loss_plan_bound', 'loss_plan_col', 'loss_plan_dir'):
        grad = torch.autograd.grad(values[key], ego, retain_graph=True, allow_unused=True)[0]
        result[key] = dict(value=float(values[key].detach()),
                           ego_output_gradient_norm=float(grad.norm()) if grad is not None else 0.)
    return result


def trace(head, pred, data):
    command = data['ego_fut_cmd'].squeeze(1).squeeze(1)
    ego = pred['ego_fut_preds'][command == 1].cumsum(dim=-2)
    scores, classes = pred['all_cls_scores'][-1].sigmoid().max(dim=-1)
    valid = scores >= head.loss_plan_col.agent_thresh
    vehicle = classes <= 4
    motion = pred['all_traj_preds'][-1].reshape(1, -1, head.fut_mode, head.fut_ts, 2)
    best = pred['all_traj_cls_scores'][-1].reshape(1, -1, head.fut_mode).argmax(dim=-1)
    chosen = motion[0, torch.arange(motion.size(1)), best[0]]
    agent_pos = pred['all_bbox_preds'][-1][0, :, None, :2] + chosen.cumsum(dim=-2)
    distance = torch.linalg.norm(agent_pos-ego[0, None], dim=-1)
    near = distance <= 3.
    counts = dict(total_queries=int(scores.numel()), after_confidence=int(valid.sum()),
        after_confidence_and_class=int((valid & vehicle).sum()),
        agent_time_pairs_within3m_after_gates=int((near & (valid & vehicle)[0, :, None]).sum()),
        agent_time_pairs_within3m_without_confidence=int((near & vehicle[0, :, None]).sum()),
        agent_time_pairs_within3m_without_any_gate=int(near.sum()),
        max_agent_score=float(scores.max()),
        ego_endpoint_displacement=float(torch.linalg.norm(ego[0, -1]-ego[0, 0])),
        direction_static_gate=bool(torch.linalg.norm(ego[0, -1]-ego[0, 0]) < 1),
        valid_future_mask=data['ego_fut_masks'].flatten().tolist())
    map_scores = pred['map_all_cls_scores'][-1].sigmoid()
    points = pred['map_all_pts_preds'][-1].clone()
    pc = head.loss_plan_bound.pc_range
    points[..., 0] = points[..., 0]*(pc[3]-pc[0])+pc[0]
    points[..., 1] = points[..., 1]*(pc[4]-pc[1])+pc[1]
    d = torch.linalg.norm(ego[:, :, None, None]-points[:, None], dim=-1).min(dim=-1).values
    for name, cls, radius in (('boundary', 2, 1.), ('divider', 0, 2.)):
        keep = map_scores[..., cls] >= .5
        counts[name] = dict(max_score=float(map_scores[..., cls].max()),
            above05=int(keep.sum()), near_time_instance_pairs_after_gate=int(((d <= radius) & keep[:, None]).sum()),
            near_time_instance_pairs_without_gate=int((d <= radius).sum()))
    # Reproduce the native boundary intersection reset, with confidence opened.
    from projects.mmdet3d_plugin.VAD.utils.plan_loss import segments_intersect
    nearest = d.argmin(dim=-1)
    chosen_points = points[torch.arange(points.size(0))[:, None], nearest]
    count_points = points.size(2)
    start = torch.cat([torch.zeros_like(ego[:, :1]), ego[:, :-1]], dim=1)
    crossing = segments_intersect(
        start[:, :, None].expand(-1, -1, count_points-1, -1).reshape(-1, 2),
        ego[:, :, None].expand(-1, -1, count_points-1, -1).reshape(-1, 2),
        chosen_points[:, :, :-1].reshape(-1, 2), chosen_points[:, :, 1:].reshape(-1, 2))
    crossing = crossing.reshape(ego.size(0), ego.size(1), count_points-1).any(dim=-1)
    nearest_distance = d.min(dim=-1).values
    before_reset = (head.loss_plan_bound.dis_thresh-nearest_distance).clamp_min(0)
    after_reset = before_reset.clone()
    for b, step in crossing.nonzero().tolist():
        after_reset[b, step:] = 0
    counts['boundary_without_confidence_geometry'] = dict(
        crossing_steps=crossing[0].tolist(), nearest_distances=nearest_distance[0].tolist(),
        penalty_before_intersection_reset=before_reset[0].tolist(),
        penalty_after_intersection_reset=after_reset[0].tolist())
    return counts


def main(boundary_only=False):
    global OUT
    if boundary_only:
        OUT = Path('diagnostics/boundary_geometry_20261227')
    assert not torch.cuda.is_available()
    assert set(os.sched_getaffinity(0)) <= set(range(10))
    ex.setup()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = ex.read(GRAD/'protocol.json')
    assert (GRAD/'complete.json').exists()
    cfg, spec = ex.config('update'), ex.manifest('update')
    gates.install_inputs('full', spec)
    ds = ex.dataset_for('update', cfg, spec)
    ds.epoch = 49
    indices = {r['token']: i for i, r in enumerate(ds.data_infos)}
    groups = ['plan'] if boundary_only else protocol['groups']
    tokens = protocol['samples']
    if boundary_only:
        tokens = [t for t in tokens if ex.read(Path('diagnostics/constraint_gates_20261227')/('plan_'+t+'.json'))['interventions']['no_confidence_gate']['loss_plan_bound']['value'] == 0]
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group in groups:
            ckpt = ex.RUNS/group/'epoch_50.pth'
            assert ex.digest(ckpt) == SHAS[group]
            model = ex.model_for(cfg, ckpt)
            model.use_grid_mask = False
            model.set_epoch(49)
            model.eval()
            before = state_hash(model)
            for token in tokens:
                out = OUT/(group+'_'+token+'.json')
                if out.exists():
                    assert ex.read(out)['checkpoint_sha'] == SHAS[group]
                    continue
                print('CONSTRAINT_FORWARD', group, token, flush=True)
                data = unwrap([ds[indices[token]]])
                with torch.no_grad():
                    img = data['img']
                    prev = model.obtain_history_bev(img[:, :-1], copy.deepcopy(data['img_metas']))
                    model.eval()
                    metas = [m[img.size(1)-1] for m in data['img_metas']]
                    features = model.extract_feat(img=img[:, -1], img_metas=metas)
                    pred = model.pts_bbox_head(features, metas, prev,
                        ego_his_trajs=data['ego_his_trajs'], ego_lcf_feat=data['ego_lcf_feat'])
                    counts = trace(model.pts_bbox_head, pred, data)
                interventions = {mode: constraints(model.pts_bbox_head, pred, data, mode) for mode in
                    ('native', 'no_confidence_gate', 'no_class_gate', 'no_confidence_or_class_gate')}
                original = ex.read(GRAD/(group+'_'+token+'.json'))
                for key, value in interventions['native'].items():
                    assert abs(original['losses'][key]-value['value']) <= 1e-7
                assert state_hash(model) == before
                ex.write(out, dict(group=group, token=token, checkpoint_sha=SHAS[group],
                    parameter_buffer_sha_before=before, parameter_buffer_sha_after=before,
                    native_matches_gradient_run=True, counts=counts, interventions=interventions,
                    intervention_scope='fixed prediction tensors only; no model mutation or optimization'))
                print('CONSTRAINT_DONE', group, token, flush=True)
                del pred, features, prev, data, img
            assert ex.digest(ckpt) == SHAS[group]
            del model
        ex.write(OUT/'complete.json', dict(protocol=protocol, checkpoints=SHAS, actual_groups=groups, actual_tokens=tokens))
        print('CONSTRAINT_DIAGNOSIS_DONE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--boundary-only', action='store_true')
    main(parser.parse_args().boundary_only)
