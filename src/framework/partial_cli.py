"""Offline partial annotation commands: demo, select and analyze."""
import argparse
import json
from pathlib import Path

from aplad.partial.diagnostics import analyze, freeze, measure


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError('duplicate JSON key')
    return data


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)


def write(path, data):
    text = json.dumps(data, allow_nan=False, sort_keys=True, indent=2)
    with path.open('x', encoding='utf-8') as f:
        f.write(text + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='synthetic only, new directory')
    demo.add_argument('directory', type=Path)
    select = commands.add_parser('select', help='freeze a blind assignment')
    select.add_argument('rows', type=Path)
    select.add_argument('output', type=Path)
    select.add_argument('--det', type=int, required=True)
    select.add_argument('--maps', type=int, required=True)
    select.add_argument('--mode', choices=['joint', 'RR', 'RA', 'AR', 'AA'], default='joint')
    select.add_argument('--criterion', choices=['score', 'h', 'planning_score', 'cognitive_score'],
                        default='score')
    for cmd in (select, demo):
        cmd.add_argument('--seed', type=int, default=42)
    audit = commands.add_parser('analyze', help='evaluate frozen decisions on separate losses')
    audit.add_argument('plan', type=Path)
    audit.add_argument('losses', type=Path)
    audit.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'select':
            write(args.output, freeze(read(args.rows), args.det, args.maps, args.seed,
                                      args.mode, args.criterion))
        elif args.command == 'analyze':
            write(args.output, analyze(read(args.plan), read(args.losses)))
        else:
            from .partial_demo import make_demo
            out = args.directory
            out.mkdir(parents=True, exist_ok=False)
            rows, run_arm = make_demo(seed=args.seed)
            write(out / 'rows.json', rows)
            plan = freeze(rows, 64, 64, args.seed)
            write(out / 'plan.json', plan)
            losses = measure(plan, run_arm)
            write(out / 'losses.json', losses)
            write(out / 'report.json', analyze(plan, losses))
            print('Synthetic only: 128 scenes, 64 D + 64 M, 576 arm evaluations.', out)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
