"""Summarize historical loss logs without comparing unlike total losses."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def task(key):
    key = key.split('.')[-1]
    if key.startswith('loss_plan_'):
        return 'plan'
    if key.startswith('loss_map_'):
        return 'map'
    if key in ('loss_cls', 'loss_bbox'):
        return 'det'
    if key in ('loss_traj', 'loss_traj_cls'):
        return 'motion'
    return None


def main(folder, output):
    result = {}
    for group in ('full', 'plan'):
        path = next(folder.glob(group+'_training_*.log.json'))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [r for r in rows if r.get('mode') == 'train' and 'loss_plan_reg' in r]
        assert rows and {r['epoch'] for r in rows} == set(range(1, 51))
        summaries = {}
        for label, selection in [('all', rows), ('epoch1', [r for r in rows if r['epoch'] == 1]),
                                 ('epoch50', [r for r in rows if r['epoch'] == 50])]:
            means = {name: statistics.mean(sum(v for k, v in r.items() if task(k) == name) for r in selection)
                     for name in ('plan', 'det', 'map', 'motion')}
            total = sum(means.values())
            summaries[label] = dict(log_windows=len(selection), weighted_task_loss_means=means,
                plan_loss_share=means['plan']/total, grad_norm_mean=statistics.mean(r['grad_norm'] for r in selection),
                grad_norm_gt35_window_fraction=statistics.mean(r['grad_norm'] > 35 for r in selection),
                plan_term_means={k: statistics.mean(r[k] for r in selection) for k in
                                ('loss_plan_reg', 'loss_plan_bound', 'loss_plan_col', 'loss_plan_dir')},
                plan_term_nonzero_window_fraction={k: statistics.mean(abs(r[k]) > 1e-8 for r in selection) for k in
                                ('loss_plan_reg', 'loss_plan_bound', 'loss_plan_col', 'loss_plan_dir')})
        result[group] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), summaries=summaries)
    output.mkdir(parents=True, exist_ok=True)
    (output/'historical_losses.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.input, args.output)
