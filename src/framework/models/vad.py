from .base import ModelAdapter


class VADAdapter(ModelAdapter):
    def requirements(self):
        return {
            "status": "source_only",
            "source": "https://github.com/hustvl/VAD",
            "variant": "VAD-v1",
            "dataset_family": "nuscenes",
            "required_inputs": ["pinned source commit from integrations/sources.json", "native VAD config", "pretrained checkpoint",
                                "nuScenes data", "VAD infos with scene-token mapping",
                                "isolated VAD Python executable"],
            "next_step": "Implement and verify scene-token to native infos subset export",
        }

    def export_training_subset(self, scene_ids, source_infos, destination):
        raise NotImplementedError("Native VAD infos export is not implemented; no training subset was written")

    def train(self, request):
        raise NotImplementedError("VAD training is not connected in the scaffold")

    def evaluate(self, request):
        raise NotImplementedError("VAD evaluation is not connected in the scaffold")

    def acquire_artifacts(self, request):
        raise NotImplementedError("VAD acquisition inference is not connected in the scaffold")
