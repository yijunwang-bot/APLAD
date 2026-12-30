"""Verify gate interventions and retain all evidence for zero-loss attribution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import tarfile


KEYS = ('loss_plan_bound', 'loss_plan_col', 'loss_plan_dir')
MODES = ('native', 'no_confidence_gate', 'no_class_gate', 'no_confidence_or_class_gate')


def audit_boundary(archive, constraint_file, output):
    previous = json.loads(constraint_file.read_text())
    with tarfile.open(archive) as tar:
        raw = {Path(m.name).name: json.load(tar.extractfile(m)) for m in tar if m.isfile()}
    complete = raw['complete.json']
    assert complete['actual_groups'] == ['plan']
    expected = [t for t in complete['protocol']['samples'] if previous['plan_'+t+'.json']['interventions']['no_confidence_gate']['loss_plan_bound']['value'] == 0]
    assert complete['actual_tokens'] == expected and len(expected) == 3
    rows = []
    for token in expected:
        row = raw['plan_'+token+'.json']
        ref = previous['plan_'+token+'.json']
        assert row['checkpoint_sha'] == ref['checkpoint_sha'] == complete['checkpoints']['plan']
        assert row['parameter_buffer_sha_before'] == row['parameter_buffer_sha_after'] == ref['parameter_buffer_sha_before']
        assert row['interventions'] == ref['interventions']
        geometry = row['counts']['boundary_without_confidence_geometry']
        before = geometry['penalty_before_intersection_reset']
        after = list(before)
        for i, crossing in enumerate(geometry['crossing_steps']):
            if crossing:
                after[i:] = [0.] * (len(after)-i)
        assert after == geometry['penalty_after_intersection_reset']
        assert max(before) > 0 and all(v == 0 for v in after)
        assert all(math.isfinite(v) for v in before+geometry['nearest_distances'])
        rows.append(dict(token=token, first_crossing_step=geometry['crossing_steps'].index(True)+1,
                         pre_reset_mean=st.mean(before), post_reset_mean=st.mean(after)))
    output.mkdir(parents=True, exist_ok=True)
    (output/'boundary_raw_probes.json').write_text(json.dumps(raw, indent=2, allow_nan=False))
    report = dict(probes_verified=3, archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  cause='native intersection reset removes positive pre-reset boundary penalties', probes=rows)
    (output/'boundary_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


def summarize(archive, gradient_file, output):
    gradients = json.loads(gradient_file.read_text())
    with tarfile.open(archive) as tar:
        raw = {Path(m.name).name: json.load(tar.extractfile(m)) for m in tar if m.isfile()}
    complete = raw['complete.json']
    protocol = gradients['protocol.json']
    assert complete['protocol'] == protocol
    assert complete['checkpoints'] == gradients['complete.json']['checkpoints']
    result = {}
    for group in protocol['groups']:
        rows = [raw[group+'_'+t+'.json'] for t in protocol['samples']]
        for r in rows:
            previous = gradients[group+'_'+r['token']+'.json']
            assert r['checkpoint_sha'] == previous['checkpoint_sha']
            assert r['parameter_buffer_sha_before'] == r['parameter_buffer_sha_after']
            assert r['parameter_buffer_sha_before'] == previous['parameter_buffer_sha_before']
            assert r['native_matches_gradient_run']
            assert set(r['interventions']) == set(MODES)
            for key in KEYS:
                assert abs(r['interventions']['native'][key]['value']-previous['losses'][key]) <= 1e-7
            for mode in MODES:
                for entry in r['interventions'][mode].values():
                    assert all(math.isfinite(v) and v >= 0 for v in entry.values())
            c = r['counts']
            assert c['total_queries'] >= c['after_confidence'] >= c['after_confidence_and_class'] >= 0
            assert c['agent_time_pairs_within3m_without_any_gate'] >= c['agent_time_pairs_within3m_without_confidence'] >= c['agent_time_pairs_within3m_after_gates']
            assert len(c['valid_future_mask']) == 6 and all(v == 1 for v in c['valid_future_mask'])
        modes = {}
        for mode in MODES:
            modes[mode] = {key: dict(
                mean_value=st.mean(r['interventions'][mode][key]['value'] for r in rows),
                nonzero_values=sum(r['interventions'][mode][key]['value'] != 0 for r in rows),
                nonzero_ego_gradients=sum(r['interventions'][mode][key]['ego_output_gradient_norm'] != 0 for r in rows),
                restored_from_native_zero=sum(r['interventions']['native'][key]['value'] == 0 and r['interventions'][mode][key]['value'] > 0 for r in rows)) for key in KEYS}
        result[group] = dict(modes=modes, counts={
            'empty_agent_confidence_probes': sum(r['counts']['after_confidence'] == 0 for r in rows),
            'empty_vehicle_after_gates_probes': sum(r['counts']['after_confidence_and_class'] == 0 for r in rows),
            'empty_boundary_confidence_probes': sum(r['counts']['boundary']['above05'] == 0 for r in rows),
            'empty_divider_confidence_probes': sum(r['counts']['divider']['above05'] == 0 for r in rows),
            'static_direction_gate_probes': sum(r['counts']['direction_static_gate'] for r in rows),
            'no_agent_within3m_after_gates_probes': sum(r['counts']['agent_time_pairs_within3m_after_gates'] == 0 for r in rows)},
            tokens=protocol['samples'])
    report = dict(probes_verified=24, archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  gradient_file_sha=hashlib.sha256(gradient_file.read_bytes()).hexdigest(), groups=result)
    output.mkdir(parents=True, exist_ok=True)
    (output/'constraint_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (output/'constraint_raw_probes.json').write_text(json.dumps(raw, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--gradients', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--boundary-archive', type=Path)
    args = parser.parse_args()
    summarize(args.archive, args.gradients, args.output)
    if args.boundary_archive:
        audit_boundary(args.boundary_archive, args.output/'constraint_raw_probes.json', args.output)
