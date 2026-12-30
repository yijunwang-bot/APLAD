"""Freeze blind decisions first. Only diagnostic copies may reveal both targets."""
import math
import random
from statistics import mean, stdev

from .allocation import allocate
from .scoring import score_pool


def freeze(rows, det, map_count, seed=42, mode='joint', criterion='score'):
    if criterion not in ('score', 'h', 'planning_score', 'cognitive_score'):
        raise ValueError('unknown criterion')
    pool = score_pool(rows)
    values = {i: (r['D'][criterion], r['M'][criterion]) for i, r in pool.items()}
    chosen = allocate(values, det, map_count, seed=seed, mode=mode)
    return {'seed': seed, 'mode': mode, 'criterion': criterion, 'det': det,
            'map_count': map_count, 'scores': pool, 'selected': chosen}


def measure(plan, run_arm, repeats=32):
    """run_arm must reset model, optimizer and RNG for each (id, arm, seed)."""
    ids = sorted(plan['scores'])
    if not 0 <= repeats <= len(ids):
        raise ValueError('invalid number of repeated scenes')
    seed = plan['seed']
    repeated = set(random.Random(seed).sample(ids, repeats))
    return {i: [{k: run_arm(i, k, seed + j) for k in ('P', 'D', 'M')}
                for j in range(3 if i in repeated else 1)] for i in ids}


def _ranks(values):
    positions = {}
    for rank, x in enumerate(sorted(values), 1):
        positions.setdefault(x, []).append(rank)
    ranks = {x: mean(v) for x, v in positions.items()}
    return [ranks[x] for x in values]


def _spearman(left, right):
    a, b = _ranks(left), _ranks(right)
    mid = (len(a) + 1) / 2
    den = math.sqrt(sum((x-mid)**2 for x in a) * sum((x-mid)**2 for x in b))
    return sum((x-mid)*(y-mid) for x, y in zip(a, b)) / den if den else None


def _gain(loss):
    if set(loss) != {'P', 'D', 'M'} or any(type(v) not in (float, int) or
                                           not math.isfinite(v) for v in loss.values()):
        raise ValueError('each background requires finite P, D, M losses')
    return {k: loss['P'] - loss[k] for k in ('D', 'M')}


def analyze(plan, losses, permutations=500):
    """Use first backgrounds for all comparisons; reserve repeats for stability."""
    scores, selected = plan['scores'], plan['selected']
    ids = sorted(losses)
    if not ids or not set(ids) <= scores.keys() or permutations < 2:
        raise ValueError('need known diagnostic IDs and at least two permutations')
    if not selected.keys() <= scores.keys() or any(k not in ('D', 'M') for k in selected.values()):
        raise ValueError('invalid assignment')
    if any(list(selected.values()).count(k) != plan[key] for k, key in
           [('D', 'det'), ('M', 'map_count')]):
        raise ValueError('assignment does not match quotas')
    gains, delta, flips = {}, {}, []
    for i in ids:
        if not losses[i]:
            raise ValueError('missing background')
        first, *extra = [_gain(v) for v in losses[i]]
        gains[i] = first
        delta[i] = first['M'] - first['D']
        flips.extend(delta[i] * (g['M'] - g['D']) < 0 for g in extra)
    chosen = {i: selected[i] for i in ids if i in selected}
    if not chosen:
        raise ValueError('diagnostic subset has no selected scenes')
    # Preserve the observed subset quotas, never re-rank the frozen policy.
    det = list(chosen.values()).count('D')
    maps = len(chosen) - det
    def value(policy):
        return mean(gains[i][k] for i, k in policy.items())

    def oracle(sign):
        pairs = {i: tuple(sign * gains[i][k] for k in ('D', 'M')) for i in ids}
        return allocate(pairs, det, maps, seed=plan['seed'], mode='joint')

    rng = random.Random(plan['seed'])
    labels = ['D'] * det + ['M'] * maps
    null = []
    for _ in range(permutations):
        # Sample both scene and task when the budget covers only part of the pool.
        null.append(value(dict(zip(rng.sample(ids, len(labels)), labels))))
    actual = value(chosen)
    criterion = plan['criterion']
    return {
        'scenes': len(ids), 'selected_count': len(chosen), 'gains': gains,
        'selected_mean': actual, 'random_mean': mean(null), 'random_std': stdev(null),
        'permutations': permutations,
        'random_tail': (1 + sum(x >= actual for x in null)) / (1 + permutations),
        'best_in_sample': value(oracle(1)), 'worst_in_sample': value(oracle(-1)),
        'selected_minus_other': mean(gains[i][k] - gains[i]['M' if k == 'D' else 'D']
                                     for i, k in chosen.items()),
        'both_negative_fraction': mean(max(g.values()) < 0 for g in gains.values()),
        'repeat_comparisons': len(flips), 'strict_flip_fraction': mean(flips) if flips else None,
        'gap_spearman': _spearman([scores[i]['M'][criterion] - scores[i]['D'][criterion]
                                   for i in ids], list(delta.values())),
        'magnitude_spearman': {k: _spearman([scores[i][k]['planning_rms'] for i in ids],
                                            [abs(gains[i][k]) for i in ids]) for k in ('D', 'M')},
    }
