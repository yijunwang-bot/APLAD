"""Merge verified numeric archives without importing the training environment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


GROUPS = ('plan', 'full', 'det', 'map', 'motion', 'random')
EPOCHS = (5, 10, 20, 30, 50)
EXPECTED = {('m0', 50)} | {(g, e) for g in GROUPS for e in EPOCHS}


def paired(values, reference, scenes):
    delta = values - reference
    names, ids = np.unique(scenes, return_inverse=True)
    assert len(names) == 150
    counts = np.bincount(ids)
    sums = np.stack([np.bincount(ids, weights=delta[:, i]) for i in range(2)], axis=1)
    draw = np.random.default_rng(42).integers(150, size=(5000, 150))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1, keepdims=True)
    return {name: {'delta': float(delta[:, i].mean()),
                   'ci95': np.percentile(boot[:, i], [2.5, 97.5]).tolist()}
            for i, name in enumerate(('plan_L2_m', 'box_collision_pct'))}


def merge(archives, output, final=False):
    files, sources, training, node_scores = {}, {}, {}, {}
    for archive in archives:
        sources[str(archive)] = hashlib.sha256(archive.read_bytes()).hexdigest()
        with tarfile.open(archive, 'r:gz') as bundle:
            for member in bundle.getmembers():
                name = member.name
                assert member.isfile() and name.endswith('.json')
                assert not name.startswith('/') and '..' not in name.split('/')
                raw = bundle.extractfile(member).read()
                data = json.loads(raw)
                if name.startswith('reports/training_'):
                    for group, evidence in data['training'].items():
                        assert group not in training
                        assert evidence['epochs'] == 50
                        training[group] = evidence
                elif name == 'reports/scores_node_verified.json':
                    assert data['total'] == len(data['scores'])
                    for row in data['scores']:
                        key = (row['group'], row['epoch'])
                        assert key not in node_scores
                        node_scores[key] = row
                else:
                    assert name.startswith('eval/') and name not in files
                    files[name] = (raw, data)
    assert set(training) == {'m0', *GROUPS}
    parent = training['m0']['checkpoints']['50']
    input_sha = training['full']['protocol']['input_sha']
    manifest = training['full']['protocol']['manifest']
    for group, evidence in training.items():
        protocol = evidence['protocol']
        assert protocol['group'] == group and protocol['epochs'] == 50
        assert protocol['batch'] == 5 and protocol['seed'] == 42
        assert protocol['lr'] == 0.000125
        if group != 'm0':
            assert protocol['parent'] == parent
            assert protocol['input_sha'] == input_sha and protocol['manifest'] == manifest
    summaries, arrays, rows = {}, {}, []
    canonical = None
    for key in sorted(EXPECTED):
        group, epoch = key
        prefix = 'eval/%s/%s/' % key
        if prefix + 'summary.json' not in files:
            continue
        summary = files[prefix + 'summary.json'][1]
        raw, frames = files[prefix + 'per_frame.json']
        assert hashlib.sha256(raw).hexdigest() == summary['frame_sha']
        assert summary['checkpoint_sha'] == training[group]['checkpoints'][str(epoch)]
        assert summary['checkpoint_sha'] == node_scores[key]['checkpoint']
        assert summary['total_frames'] == len(frames) == 6019
        assert summary['val_sha'] == 'cf325381b984a36fbac21121d45a8386cf358fbb59b3c62c4a564576e667a685'
        assert summary['map_sha'] == '682ec9a31ade84318022def2f718dfcf00ee5e3bad2852d1ed8c12f468dfb357'
        sequence = [(r['token'], r['scene'], bool(r['fut_valid_flag'])) for r in frames]
        assert len({t for t, _, _ in sequence}) == 6019
        if canonical is None:
            canonical = sequence
        assert sequence == canonical
        valid = [r for r in frames if r['fut_valid_flag']]
        assert len(valid) == summary['valid_frames'] == 5119
        values = np.array([[sum(r['plan_L2_%ds' % i] for i in (1, 2, 3))/3,
                            100*sum(r['plan_obj_box_col_%ds' % i] for i in (1, 2, 3))/3]
                           for r in valid], dtype=np.float64)
        assert np.isfinite(values).all()
        assert np.allclose(values.mean(axis=0), [summary[n]['avg'] for n in
                                                ('plan_L2_m', 'box_collision_pct')])
        arrays[key] = values
        summaries[key] = summary
        rows.append(node_scores[key])
    assert set(arrays) == set(node_scores)
    assert len({s['checkpoint_sha'] for s in summaries.values()}) == len(summaries)
    missing = sorted(EXPECTED - set(arrays))
    if final and missing:
        raise ValueError('Final report requires all 31 assessments; missing: %s' % missing)
    scenes = [s for _, s, valid in canonical if valid]
    comparisons = []
    for key, values in arrays.items():
        group, epoch = key
        for reference in (('m0', 50), ('plan', epoch), ('full', epoch)):
            if group != 'm0' and group != reference[0] and reference in arrays:
                comparisons.append(dict(group=group, epoch=epoch, reference=reference[0],
                                        **paired(values, arrays[reference], scenes)))
    result = dict(complete=final, expected=31, observed=len(rows), missing=missing,
                  archives=sources, training=training, scores=rows, comparisons=comparisons,
                  method='Paired 150-scene bootstrap, 5000 draws, seed 42, frame weighted; '
                         'differences are group minus reference; not training-seed uncertainty.')
    output.mkdir(parents=True, exist_ok=True)
    tag = 'final' if final else 'interim'
    (output/(tag+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False))
    with (output/(tag+'.csv')).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(tag, len(rows), '/31;', len(comparisons), 'paired comparisons; missing', missing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    merge(args.archives, args.output, args.final)
