"""Cumulative purchased-label permissions, independent of selection scores."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingPlan:
    pool: tuple
    purchased: frozenset
    parent: str

    @classmethod
    def build(cls, pool, history, purchases, parent, previous=None):
        pool = tuple(pool)
        if not pool or len(set(pool)) != len(pool) or not all(isinstance(x, str) and x for x in pool):
            raise ValueError('Planning pool must contain unique nonempty IDs')
        if not isinstance(parent, str) or not parent:
            raise ValueError('A common M0 identifier is required')
        history, purchases = frozenset(map(tuple, history)), frozenset(map(tuple, purchases))
        for entry in history | purchases:
            if len(entry) != 2 or entry[0] not in pool or entry[1] not in ('D', 'M'):
                raise ValueError('Unknown sample or auxiliary task')
        if previous is not None:
            if previous.pool != pool or previous.parent != parent:
                raise ValueError('Planning pool and M0 cannot change across rounds')
            if not previous.purchased <= history:
                raise ValueError('Historical supervision cannot be revoked')
        return cls(pool, history | purchases, parent)

    def tasks(self, sample):
        if sample not in self.pool:
            raise ValueError('Sample outside the frozen planning pool')
        return frozenset(t for t in ('D', 'M') if (sample, t) in self.purchased)

    def indices(self, batch, task):
        if task not in ('D', 'M'):
            raise ValueError(task)
        return [i for i, sample in enumerate(batch) if task in self.tasks(sample)]

    def added_cost(self, previous, prices):
        if previous.parent != self.parent or previous.pool != self.pool or not previous.purchased <= self.purchased:
            raise ValueError('Incompatible previous ledger')
        if set(prices) != {'D', 'M'} or any(type(v) is not int or v <= 0 for v in prices.values()):
            raise ValueError('Positive integer prices required')
        return sum(prices[task] for _, task in self.purchased - previous.purchased)


def task_losses(plan, batch, planning, detection, mapping):
    """Each callback owns its native valid-element denominator and loss weights.

    Missing tasks are absent, not fabricated negatives or post-hoc weighted zeros.
    Callbacks receive the complete visible sub-batch, never individual samples.
    """
    for sample in batch:
        plan.tasks(sample)
    if not batch:
        raise ValueError('Empty training batch')
    result = dict(planning(list(range(len(batch)))))
    audit = {'P': len(batch)}
    for task, callback in (('D', detection), ('M', mapping)):
        selected = plan.indices(batch, task)
        audit[task] = len(selected) if selected else None
        if selected:
            terms = callback(selected)
            if result.keys() & terms.keys():
                raise ValueError('Loss names overlap across tasks')
            result.update(terms)
    return result, audit


def replay_infos(plan, shards):
    """Build the complete planning dataset; never silently drop uncached history."""
    records = {}
    for shard in shards:
        for row in shard:
            token = row['token']
            if token in records:
                raise ValueError('Duplicate token across history/candidate shards')
            records[token] = row
    if set(records) != set(plan.pool):
        raise ValueError('Dataset must exactly match the frozen planning pool')
    return [records[token] for token in plan.pool]
