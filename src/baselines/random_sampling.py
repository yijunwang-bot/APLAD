import random
from framework.strategies.base import AcquisitionStrategy


class RandomSampling(AcquisitionStrategy):
    def select(self, pool_ids, labeled_ids, budget, seed, artifacts=None):
        if type(budget) is not int or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        candidates = sorted(set(pool_ids) - set(labeled_ids))
        if budget > len(candidates):
            raise ValueError("Requested budget exceeds remaining pool")
        return random.Random(seed).sample(candidates, budget)
