"""Source-level integration of the official TransFuser 2022 implementation.

CARLA routes are not nuScenes scenes. Execution stays disabled until a route
dataset adapter and the pinned model environment have been verified.
"""
from .base import ModelAdapter


class TransFuserAdapter(ModelAdapter):
    def requirements(self):
        return {
            "status": "source_only",
            "source": "https://github.com/autonomousvision/transfuser",
            "branch": "2022",
            "dataset_family": "carla",
            "required_inputs": ["pinned source commit from integrations/sources.json",
                                "isolated TransFuser Python executable",
                                "CARLA route dataset and route-level split manifest",
                                "model configuration and initialization checkpoint",
                                "matching CARLA server for closed-loop evaluation"],
            "next_step": "Implement route-level dataset adapter and native subset selection",
        }

    def export_training_subset(self, scene_ids, source_infos, destination):
        raise NotImplementedError("TransFuser route subset export is not connected")

    def train(self, request):
        raise NotImplementedError("TransFuser training is not connected; no process was launched")

    def evaluate(self, request):
        raise NotImplementedError("TransFuser evaluation is not connected")

    def acquire_artifacts(self, request):
        raise NotImplementedError("TransFuser acquisition inference is not connected")
