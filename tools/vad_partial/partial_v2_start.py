"""Fail-closed v2 startup/preflight. Does not execute a training loop."""
import argparse
import json
from pathlib import Path

from aplad.partial.training import TrainingPlan
import partial_v2_runtime as runtime


def prepare(request):
    previous = request.get('previous')
    if previous is not None:
        previous = TrainingPlan.build(previous['pool'], previous['purchased'], [], previous['parent'])
    plan = TrainingPlan.build(request['pool'], request['history'], request['purchases'],
                              request['parent'], previous)
    files = request['annotation_files']
    if not files or len(set(files)) != len(files) or not all(Path(p).is_file() for p in files):
        raise ValueError('Every historical/candidate annotation shard must exist exactly once')
    config = request['config']
    if any(type(config.get(k)) is not int or config[k] <= 0 for k in ('batch', 'epochs')):
        raise ValueError('Explicit positive batch and epoch counts required')
    policy = runtime.protocol(plan, request['checkpoint'], config)
    # No dataset loading, optimizer creation or parameter update in preflight.
    return plan, policy


def initialize(request, model_factory, optimizer_factory, scheduler_factory):
    """Build a fresh-M0 run or resume the exact same run; never take a step.

    Factories are supplied by the existing architecture/runner so this layer
    cannot silently replace its optimizer, warmup or scheduling conventions.
    """
    plan, policy = prepare(request)
    model = model_factory(request['checkpoint'])
    optimizer = optimizer_factory(model, request['config'])
    scheduler = scheduler_factory(optimizer, request['config'])
    counters = (0, 0)
    if request.get('resume'):
        counters = runtime.resume(request['resume'], model, optimizer, scheduler, policy)
    return dict(plan=plan, protocol=policy, model=model, optimizer=optimizer,
                scheduler=scheduler, epoch=counters[0], step=counters[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    plan, policy = prepare(json.loads(args.request.read_text()))
    print(json.dumps(dict(status='preflight_passed', protocol=policy,
                          planning_frames=len(plan.pool), optimizer_updates=0)))


if __name__ == '__main__':
    main()
