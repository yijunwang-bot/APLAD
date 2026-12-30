from abc import ABC, abstractmethod


class ModelAdapter(ABC):
    """Model implementations live in their own repositories and environments."""

    @abstractmethod
    def requirements(self):
        raise NotImplementedError

    @abstractmethod
    def export_training_subset(self, scene_ids, source_infos, destination):
        """Create native annotation subset without dropping scene history."""
        raise NotImplementedError

    @abstractmethod
    def train(self, request):
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, request):
        raise NotImplementedError

    @abstractmethod
    def acquire_artifacts(self, request):
        """Produce prediction/uncertainty/features required by a strategy."""
        raise NotImplementedError
