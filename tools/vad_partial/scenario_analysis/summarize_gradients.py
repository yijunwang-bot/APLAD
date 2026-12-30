"""Audit and aggregate fixed-checkpoint gradient probes without torch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import tarfile


def aggregate(archive, output):
    from analyze import SHAS
    expected = dict(m0='6bcfbe36024b6c359bcc1ccf41b03be7d299006dd8c1fe8827afb3513d2a1852',
                    full=SHAS['full'], plan=SHAS['plan'])
    with tarfile.open(archive) as tar:
        data = {Path(m.name).name: json.load(tar.extractfile(m)) for m in tar if m.isfile()}
    protocol = data['protocol.json']
    assert data['complete.json']['protocol'] == protocol
    assert data['complete.json']['checkpoints'] == expected
    assert len(protocol['samples']) == len(set(protocol['samples'])) == 8
    assert set(protocol['groups']) == set(expected)
    summary = {}
    for group in expected:
        rows = [data[group+'_'+t+'.json'] for t in protocol['samples']]
        assert len({r['scene'] for r in rows}) == 8
        for r in rows:
            assert r['checkpoint_sha'] == expected[group]
            assert r['parameter_buffer_sha_before'] == r['parameter_buffer_sha_after']
            assert r['no_optimizer']
            assert all(math.isfinite(v) for v in r['losses'].values())
            for scope in r['scopes'].values():
                assert all(math.isfinite(v) and v >= 0 for v in scope['norms'].values())
                assert all(v is None or math.isfinite(v) and abs(v) <= 1.000001 for v in scope['cosines'].values())
        scopes = {}
        for scope in rows[0]['scopes']:
            values = [r['scopes'][scope] for r in rows]
            norms = {task: st.mean(v['norms'][task] for v in values) for task in values[0]['norms']}
            cosines = {}
            for pair in ('plan__det', 'plan__map', 'plan__motion', 'plan_reg__plan_constraints'):
                available = [v['cosines'][pair] for v in values if v['cosines'][pair] is not None]
                cosines[pair] = dict(nonzero_pairs=len(available), negative=sum(x < 0 for x in available),
                                     mean=st.mean(available) if available else None)
            sweep = {}
            for alpha in ('0', '0.1', '0.25', '0.5', '1', '2'):
                vals = [v['auxiliary_scale_sweep'][alpha] for v in values]
                projections = [v['plan_projection_ratio'] for v in vals if v['plan_projection_ratio'] is not None]
                cos = [v['cosine_with_plan'] for v in vals if v['cosine_with_plan'] is not None]
                sweep[alpha] = dict(mean_cosine_with_plan=st.mean(cos) if cos else None,
                    median_plan_projection_ratio=st.median(projections) if projections else None,
                    negative_projection=sum(v < 0 for v in projections),
                    mean_norm=st.mean(v['norm'] for v in vals),
                    mean_clip35_factor=st.mean(v['global_clip35_factor'] for v in vals))
            ratios = {}
            for task in ('det', 'map', 'motion'):
                ratios[task] = st.median(v['norms'][task]/v['norms']['plan'] for v in values if v['norms']['plan'] > 1e-20)
            scopes[scope] = dict(mean_norms=norms, cosine_stats=cosines,
                                 median_aux_to_plan_norm_ratio=ratios, scale_sweep=sweep)
        summary[group] = dict(samples=len(rows), loss_weights=rows[0]['loss_weights'],
            mean_task_losses={k: st.mean(r['task_losses'][k] for r in rows) for k in rows[0]['task_losses']},
            activation_sum={k: sum(r['activation'][k] for r in rows) for k in rows[0]['activation']},
            exact_zero_constraints=sum(all(r['losses'][k] == 0 for k in ('loss_plan_bound', 'loss_plan_col', 'loss_plan_dir')) for r in rows),
            exact_zero_constraint_gradient=sum(r['scopes']['all']['norms']['plan_constraints'] == 0 for r in rows),
            scopes=scopes)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest(),
        protocol=protocol, checkpoint_hashes=expected, probes_verified=24, groups=summary,
        caveat='8 fixed training probes, eval-mode local Euclidean gradients; not optimizer updates or training-seed uncertainty')
    (output/'gradient_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (output/'gradient_raw_probes.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(json.dumps({g: {'backbone': r['scopes']['backbone'], 'activation': r['activation_sum'],
                          'zero_constraints': r['exact_zero_constraints']} for g, r in summary.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    aggregate(args.archive, args.output)
