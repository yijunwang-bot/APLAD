import copy
import unittest
from pathlib import Path

from framework.config import load_experiment
from framework.datasets.nuscenes import load_manifest
from framework.runner import make_plan
from baselines.random_sampling import RandomSampling

ROOT = Path(__file__).resolve().parents[1]


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.config = load_experiment(ROOT / "configs/experiments/vad_nuscenes_random_demo.json")
        self.manifest = load_manifest(ROOT / "examples/nuscenes_scene_manifest.json")

    def test_reproducible_and_order_independent(self):
        a = make_plan(self.config, self.manifest)
        shuffled = copy.deepcopy(self.manifest)
        shuffled["scenes"].reverse()
        self.assertEqual(a, make_plan(self.config, shuffled))

    def test_no_evaluation_leakage_or_repeat_acquisition(self):
        rounds = make_plan(self.config, self.manifest)
        acquired = set()
        for item in rounds:
            self.assertFalse(acquired.intersection(item["selected_ids"]))
            acquired.update(item["selected_ids"])
            self.assertEqual(acquired, set(item["labeled_ids"]))
            self.assertFalse(acquired.intersection(item["pool_ids"]))
            self.assertTrue(all(x.startswith("demo-train-") for x in acquired))
        self.assertEqual([len(r["labeled_ids"]) for r in rounds], [2, 4, 6])

    def test_budget_overflow_fails(self):
        self.config["active_learning"]["budget_per_round"] = 20
        with self.assertRaises(ValueError):
            make_plan(self.config, self.manifest)

    def test_dataset_version_mismatch_fails(self):
        self.manifest["version"] = "v1.0-trainval"
        with self.assertRaises(ValueError):
            make_plan(self.config, self.manifest)

    def test_labeled_samples_excluded(self):
        self.assertEqual(RandomSampling().select(["a", "b"], ["a"], 1, 42), ["b"])


if __name__ == "__main__":
    unittest.main()
