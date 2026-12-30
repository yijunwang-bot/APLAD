"""Read-only checkpoint gradients on fixed training probes; never optimize."""
import argparse
import copy
import fcntl
import hashlib
import itertools
import os
from pathlib import Path
import sys

import experiment as ex
import gates
import supervision
import torch
from verify import unwrap


SHAS = {
    'm0': '6bcfbe36024b6c359bcc1ccf41b03be7d299006dd8c1fe8827afb3513d2a1852',
    'full': '2481fc9697f65c823b6978f51f80bc7f0e90bc23412b75000e3ae8a10d0ed731',
    'plan': '4056c95dbba8ad5494a4920e0560d4624ea5adad80e670521f647f268e1a9514'}
OUT = Path('diagnostics/gradient_conflict_20261227')


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def family(key):
    base = key.split('.')[-1]
    if base.startswith('loss_plan_'):
        return 'plan'
    if base.startswith('loss_map_'):
        return 'map'
    if base in ('loss_traj', 'loss_traj_cls'):
        return 'motion'
    if base in ('loss_cls', 'loss_bbox'):
        return 'det'
    raise ValueError(key)


def dot(a, b, indices):
    return sum(float((a[i].double()*b[i].double()).sum())
               for i in indices if a[i] is not None and b[i] is not None)


def geometry(grads, indices):
    names = list(grads)
    gram = {a: {b: dot(grads[a], grads[b], indices) for b in names} for a in names}
    norms = {a: max(gram[a][a], 0)**.5 for a in names}
    cos = {a+'__'+b: gram[a][b]/(norms[a]*norms[b]) if norms[a]*norms[b] > 1e-20 else None
           for a, b in itertools.combinations(names, 2)}
    scales = {}
    for alpha in (0, .1, .25, .5, 1, 2):
        weights = dict(plan=1., det=alpha, map=alpha, motion=alpha)
        norm2 = sum(weights[a]*weights[b]*gram[a][b] for a in weights for b in weights)
        projection = sum(weights[a]*gram['plan'][a] for a in weights)
        scales[str(alpha)] = dict(norm=max(0, norm2)**.5,
            plan_projection_ratio=projection/gram['plan']['plan'] if gram['plan']['plan'] > 1e-20 else None,
            cosine_with_plan=projection/(norms['plan']*max(0, norm2)**.5) if norms['plan']*max(0, norm2)**.5 > 1e-20 else None,
            global_clip35_factor=min(1., 35/max(norm2**.5, 1e-20)))
    return dict(norms=norms, cosines=cos, gram=gram, auxiliary_scale_sweep=scales)


def main(args):
    assert not torch.cuda.is_available()
    assert set(os.sched_getaffinity(0)) <= set(range(10))
    ex.setup()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ['TRACE_PATH'] = str(OUT/'full_label_access.jsonl')
    spec = ex.manifest('update')
    cfg = ex.config('update')
    gates.install_inputs('full', spec)
    supervision.install('full', spec)
    ds = ex.dataset_for('update', cfg, spec)
    ds.epoch = 49
    # Selection uses metadata/GT only, independent of checkpoint performance.
    # One valid, nonempty frame per scene, evenly spaced in sorted scene order.
    candidates = {}
    for i, r in enumerate(ds.data_infos):
        if r['frame_idx'] >= 4 and r['fut_valid_flag'] and len(r['gt_names']):
            candidates.setdefault(r['scene_token'], i)
    scenes = sorted(candidates)
    selected = [candidates[scenes[i*len(scenes)//args.samples]] for i in range(args.samples)]
    protocol = dict(samples=[ds.data_infos[i]['token'] for i in selected],
                    input_sha=spec['audit']['sha256'], split='update_training_probes',
                    groups=args.groups, mode='eval, fixed training augmentation at epoch49, GridMask off',
                    no_optimizer=True, no_parameter_update=True, cpu=list(os.sched_getaffinity(0)))
    if (OUT/'protocol.json').exists():
        assert ex.read(OUT/'protocol.json') == protocol
    ex.write(OUT/'protocol.json', protocol)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group in args.groups:
            ckpt = ex.RUNS/group/'epoch_50.pth'
            print('CHECKPOINT_VERIFY', group, flush=True)
            assert ex.digest(ckpt) == SHAS[group]
            model = ex.model_for(cfg, ckpt)
            model.use_grid_mask = False
            model.set_epoch(49)
            model.eval()
            before = state_hash(model)
            params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            scopes = dict(all=list(range(len(params))),
                backbone=[i for i, (n, _) in enumerate(params) if n.startswith('img_backbone.')],
                neck=[i for i, (n, _) in enumerate(params) if n.startswith('img_neck.')],
                bev_encoder=[i for i, (n, _) in enumerate(params) if '.transformer.encoder.' in n])
            weights = {n: float(m.loss_weight) for n, m in model.pts_bbox_head.named_modules() if hasattr(m, 'loss_weight')}
            for i in selected:
                token = ds.data_infos[i]['token']
                result_path = OUT/(group+'_'+token+'.json')
                if result_path.exists():
                    assert ex.read(result_path)['checkpoint_sha'] == SHAS[group]
                    continue
                print('PROBE_FORWARD', group, token, flush=True)
                data = unwrap([ds[i]])
                img = data['img']
                previous = model.obtain_history_bev(img[:, :-1], copy.deepcopy(data['img_metas']))
                model.eval()
                metas = [m[img.size(1)-1] for m in data['img_metas']]
                features = model.extract_feat(img=img[:, -1], img_metas=metas)
                pred = model.pts_bbox_head(features, metas, previous,
                    ego_his_trajs=data['ego_his_trajs'], ego_lcf_feat=data['ego_lcf_feat'])
                scores, classes = pred['all_cls_scores'][-1].sigmoid().max(dim=-1)
                activation = dict(vehicle_above_05=int(((scores >= .5) & (classes <= 4)).sum()),
                    all_agents_above_05=int((scores >= .5).sum()),
                    map_boundary_above_05=int((pred['map_all_cls_scores'][-1].sigmoid()[..., 2] >= .5).sum()),
                    map_divider_above_05=int((pred['map_all_cls_scores'][-1].sigmoid()[..., 0] >= .5).sum()))
                losses = model.pts_bbox_head.loss(data['gt_bboxes_3d'], data['gt_labels_3d'],
                    data['map_gt_bboxes_3d'], data['map_gt_labels_3d'], pred,
                    data['ego_fut_trajs'], data['ego_fut_masks'], data['ego_fut_cmd'],
                    data['gt_attr_labels'], img_metas=metas)
                assert all(torch.isfinite(x).all() for x in losses.values())
                objectives = {g: sum(v for k, v in losses.items() if family(k) == g)
                              for g in ('plan', 'det', 'map', 'motion')}
                objectives.update(plan_reg=losses['loss_plan_reg'],
                    plan_constraints=sum(v for k, v in losses.items() if family(k) == 'plan' and k != 'loss_plan_reg'))
                grads = {}
                for name, loss in objectives.items():
                    print('PROBE_GRAD', group, token, name, flush=True)
                    grad = torch.autograd.grad(loss, [p for _, p in params], retain_graph=True, allow_unused=True)
                    assert all(g is None or torch.isfinite(g).all() for g in grad)
                    grads[name] = [None if g is None else g.detach().clone() for g in grad]
                assert state_hash(model) == before
                result = dict(group=group, token=token, scene=ds.data_infos[i]['scene_token'],
                    checkpoint_sha=SHAS[group], parameter_buffer_sha_before=before,
                    parameter_buffer_sha_after=before, loss_weights=weights, activation=activation,
                    losses={k: float(v.detach()) for k, v in losses.items()},
                    task_losses={k: float(v.detach()) for k, v in objectives.items()},
                    scopes={s: geometry(grads, ids) for s, ids in scopes.items() if ids},
                    used_gt_boxes=len(data['gt_labels_3d'][0]), no_optimizer=True)
                ex.write(result_path, result)
                print('PROBE_DONE', group, token, flush=True)
                del grads, objectives, losses, pred, features, previous, data, img
            assert ex.digest(ckpt) == SHAS[group]
            del model
        ex.write(OUT/'complete.json', dict(protocol=protocol, checkpoints=SHAS))
        print('GRADIENT_DIAGNOSIS_DONE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--groups', nargs='+', choices=tuple(SHAS), default=['m0', 'full', 'plan'])
    args = parser.parse_args()
    assert 0 < args.samples <= 70
    main(args)
