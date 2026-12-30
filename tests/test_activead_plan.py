import unittest
from pathlib import Path

from framework.config import load_experiment
from framework.runner import make_plan


ROOT = Path(__file__).resolve().parents[1]


class ActiveADPlanTests(unittest.TestCase):
    def setUp(self):
        self.config = load_experiment(ROOT / "configs/experiments/activead_nuscenes_initial.json")
        self.config["active_learning"]["initial_budget"] = 1
        self.manifest = {
            "version": "v1.0-trainval",
            "scenes": [
                dict(scene_token="usable", split="train", annotation_status="available",
                     activead=dict(environment="DS", left_count=0, right_count=0, mean_speed_mps=3)),
                dict(scene_token="hidden", split="train", annotation_status="unavailable"),
                dict(scene_token="heldout", split="val", annotation_status="available"),
            ],
        }

    def test_first_round_reads_only_eligible_scene_features(self):
        only_round, = make_plan(self.config, self.manifest)
        self.assertEqual(only_round["selected_ids"], ["usable"])
        self.assertEqual(only_round["labeled_ids"], ["usable"])
        self.assertEqual(only_round["pool_ids"], [])
        self.assertEqual(only_round["strata"]["pool"], 1)
        self.assertEqual(only_round["status"], "planned_not_trained")

    def test_cannot_plan_incremental_rounds_from_initial_features(self):
        self.config["active_learning"]["acquisition_rounds"] = 1
        with self.assertRaisesRegex(ValueError, "only initial"):
            make_plan(self.config, self.manifest)
