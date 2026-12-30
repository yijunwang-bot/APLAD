"""Post-hoc GT-only interaction stratification of fixed holdout predictions."""
import argparse
import hashlib
import json
import os
import pickle
import tarfile
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

GROUPS = ('plan', 'full', 'det', 'map', 'motion', 'random')
SHAS = dict(zip(GROUPS, (
    '4056c95dbba8ad5494a4920e0560d4624ea5adad80e670521f647f268e1a9514',
    '2481fc9697f65c823b6978f51f80bc7f0e90bc23412b75000e3ae8a10d0ed731',
    '67a05ddb541aca324f91473d556b6223ca0f3a81fee18949052c3c5e239dddb0',
    '4e2aa9a44f2e2a606caa689f8d7dee498174b203cda1aeea6bc278ec515ba4b4',
    '798b99eccf822528e21d2c3cb044a050c087b4127bdce6173c7f5cbc33db8be8',
    '23e1e0ca6fb8c454e427778a0bae8dc770f1ed3ed9f16cbc6347f42cb21a063c')))


def classify(info, radius=8):
    pos = np.asarray(info['gt_boxes'])[:, :2]
    names = np.asarray(info['gt_names'])
    n = len(pos)
    offsets = np.asarray(info['gt_agent_fut_trajs']).reshape(n, 6, 2)
    masks = np.asarray(info['gt_agent_fut_masks']).astype(bool)
    future = pos[:, None, :] + offsets.cumsum(axis=1)
    ego = np.asarray(info['gt_ego_fut_trajs']).cumsum(axis=0)
    distance = np.linalg.norm(future - ego[None, :, :], axis=-1)
    distance[~masks] = np.inf
    # Include current proximity, but require evidence of actual agent motion.
    nearest = np.minimum(np.linalg.norm(pos, axis=1), distance.min(axis=1)) if n else np.array([])
    speed = np.linalg.norm(np.asarray(info['gt_velocity']).reshape(n, 2), axis=1)
    displacement = np.linalg.norm(offsets.cumsum(axis=1), axis=-1)
    moving = (np.where(np.isfinite(speed), speed, 0) >= 1) | ((displacement * masks).max(axis=1) >= 2 if n else np.array([], dtype=bool))
    vehicles = np.isin(names, ['car', 'truck', 'bus', 'trailer', 'construction_vehicle'])
    vru = np.isin(names, ['pedestrian', 'bicycle', 'motorcycle'])
    close = (nearest < radius) & moving & (vehicles | vru)
    if np.any(close & vru):
        label = 'vru_near_path'
    elif np.any(close & vehicles & (np.max(np.abs(offsets.cumsum(axis=1)[:, :, 0]) * masks, axis=1) >= 2)):
        label = 'vehicle_lateral_interaction'
    elif np.any(close & vehicles & (pos[:, 1] > 0) & (np.abs(pos[:, 0]) < 3)):
        label = 'moving_lead_candidate'
    elif np.any(close):
        label = 'other_near_dynamic'
    elif np.argmax(info['gt_ego_fut_cmd']) != 2:
        label = 'turn_without_near_dynamic'
    else:
        label = 'straight_without_near_dynamic'
    return dict(type=label, high_interaction=bool(close.any()),
                near_dynamic=int(close.sum()),
                nearby_moving=int(((np.linalg.norm(pos, axis=1) < 20) & moving).sum()))


def paired_ci(a, b, scenes):
    names, ids = np.unique(scenes, return_inverse=True)
    delta = a - b
    counts = np.bincount(ids)
    sums = np.stack([np.bincount(ids, weights=delta[:, j]) for j in range(2)], axis=1)
    draws = np.random.default_rng(42).integers(len(names), size=(5000, len(names)))
    samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return dict(delta=delta.mean(axis=0).tolist(),
                ci95=np.percentile(samples, [2.5, 97.5], axis=0).T.tolist())


def analyze(folder, output):
    with tarfile.open(folder / 'holdout96_eval_inputs.tar.gz') as tar:
        raw = tar.extractfile('holdout_log_disjoint_20261225/inputs/val/train.pkl').read()
        assert hashlib.sha256(raw).hexdigest() == '33acad5c7ffb63147b3ec3a98c0ac075cea497461b155c3b2c5bf7c63b86b90d'
        infos = pickle.loads(raw)['infos']
    truth = {i['token']: i for i in infos}
    assert len(truth) == 3849
    rows, summaries = {}, {}
    for node in ('11', '5'):
        with tarfile.open(folder / ('holdout96_scenario_metrics_' + node + '.tar.gz')) as tar:
            for member in tar:
                group = member.name.split('/')[-3]
                data = json.load(tar.extractfile(member))
                if member.name.endswith('per_frame.json'):
                    rows[group] = data
                else:
                    summaries[group] = data
                    raw_frames = tar.extractfile(member.name.replace('inference.json', 'per_frame.json')).read()
                    assert hashlib.sha256(raw_frames).hexdigest() == data['frame_sha']
    assert set(rows) == set(summaries) == set(GROUPS)
    tokens = [r['token'] for r in rows['plan']]
    assert len(tokens) == len(set(tokens)) == 3849 and set(tokens) == set(truth)
    sequence = [(r['token'], r['scene'], bool(r['fut_valid_flag'])) for r in rows['plan']]
    valid_ids = [i for i, r in enumerate(rows['plan']) if r['fut_valid_flag']]
    assert len(valid_ids) == 3273
    valid_tokens = [tokens[i] for i in valid_ids]
    scenes = np.array([truth[t]['scene_token'] for t in valid_tokens])
    assert len(set(scenes)) == 96
    values = {}
    for g in GROUPS:
        assert sequence == [(r['token'], r['scene'], bool(r['fut_valid_flag'])) for r in rows[g]]
        assert summaries[g]['checkpoint_sha'] == SHAS[g]
        assert summaries[g]['val_sha'] == '33acad5c7ffb63147b3ec3a98c0ac075cea497461b155c3b2c5bf7c63b86b90d'
        assert all(r['scene'] == truth[r['token']]['scene_token'] and bool(r['fut_valid_flag']) == bool(truth[r['token']]['fut_valid_flag']) for r in rows[g])
        values[g] = np.array([[sum(rows[g][i]['plan_L2_%ds' % t] for t in (1, 2, 3))/3,
                               100*sum(rows[g][i]['plan_obj_box_col_%ds' % t] for t in (1, 2, 3))/3] for i in valid_ids])
        assert np.isfinite(values[g]).all()
        assert np.allclose(values[g].mean(axis=0), [summaries[g][k]['avg'] for k in ('plan_L2_m', 'box_collision_pct')])
    labels = {t: classify(truth[t]) for t in valid_tokens}
    strata = {'all': np.ones(len(valid_tokens), dtype=bool)}
    strata.update({kind: np.array([labels[t]['type'] == kind for t in valid_tokens]) for kind in sorted({v['type'] for v in labels.values()})})
    for radius in (5, 8, 12):
        high = np.array([classify(truth[t], radius)['high_interaction'] for t in valid_tokens])
        strata['high_%dm' % radius] = high
        strata['low_%dm' % radius] = ~high
        # Scene-level strata use GT interaction exposure, never model performance.
        rate = {s: float(high[scenes == s].mean()) for s in set(scenes)}
        strata['scene_high_%dm' % radius] = np.array([rate[s] >= .2 for s in scenes])
        strata['scene_low_%dm' % radius] = ~strata['scene_high_%dm' % radius]
    results = {}
    for key, mask in strata.items():
        if not mask.any():
            continue
        results[key] = dict(frames=int(mask.sum()), scenes=len(set(scenes[mask])),
            scores={g: values[g][mask].mean(axis=0).tolist() for g in GROUPS},
            differences_vs_plan={g: paired_ci(values[g][mask], values['plan'][mask], scenes[mask]) for g in GROUPS if g != 'plan'})
    names, ids = np.unique(scenes, return_inverse=True)
    high = strata['high_8m']
    delta = values['full'] - values['plan']
    draws = np.random.default_rng(42).integers(len(names), size=(5000, len(names)))
    components = []
    for mask in (high, ~high):
        counts = np.bincount(ids, weights=mask)
        sums = np.stack([np.bincount(ids, weights=delta[:, j]*mask) for j in range(2)], axis=1)
        components.append(sums[draws].sum(axis=1)/counts[draws].sum(axis=1)[:, None])
    interaction = dict(contrast='(full-plan) high minus (full-plan) low',
        delta=(delta[high].mean(axis=0)-delta[~high].mean(axis=0)).tolist(),
        ci95=np.percentile(components[0]-components[1], [2.5, 97.5], axis=0).T.tolist())
    output.mkdir(parents=True, exist_ok=True)
    result = dict(dataset='log-disjoint holdout96', total_frames=3849, valid_frames=3273,
                  fixed_epoch=50, seed=42, bootstrap_draws=5000, strata=results,
                  interaction_contrast=interaction,
                  labels=labels, source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('holdout96*.tar.gz')})
    (output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    lines = ['| Stratum | Frames | Scenes | ' + ' | '.join(GROUPS) + ' |', '|---|---:|---:|' + '---:|'*6]
    for k, v in results.items():
        lines.append('| %s | %d | %d | %s |' % (k, v['frames'], v['scenes'], ' | '.join('%.4f / %.4f%%' % tuple(v['scores'][g]) for g in GROUPS)))
    (output / 'tables.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('Primary full minus plan:', json.dumps({k: results[k]['differences_vs_plan']['full'] for k in ('low_8m', 'high_8m')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.input, args.output)
