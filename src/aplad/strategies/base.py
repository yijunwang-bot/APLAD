from abc import ABC, abstractmethod


class AcquisitionStrategy(ABC):
    """Select unique pool IDs; future methods may consume model artifacts."""

    @abstractmethod
    def select(self, pool_ids, labeled_ids, budget, seed, artifacts=None):
        """Return selected IDs; never inspect validation/test labels."""
        raise NotImplementedError
