import unittest
from pathlib import Path

from framework.config import read_json
from framework.datasets.nuscenes import load_manifest, training_pool
from baselines.coreset import coreset_update


ROOT = Path(__file__).resolve().parents[1]


class CoreSetTests(unittest.TestCase):
    def setUp(self):
        self.strategy = read_json(ROOT / "configs/strategies/coreset.json")
        self.manifest = load_manifest(ROOT / "examples/nuscenes_scene_manifest.json")
        self.artifacts = read_json(ROOT / "examples/coreset/synthetic_embeddings.json")
        self.labeled = set(self.artifacts["labeled_ids"])
        self.remaining = set(training_pool(self.manifest)) - self.labeled

    def select(self, budget):
        return coreset_update(self.strategy, self.manifest, 1, self.labeled,
                              self.remaining, budget, 42, self.artifacts)

    def test_farthest_selection_recomputes_distances(self):
        selected, details = self.select(2)
        self.assertEqual(selected, ["demo-train-05", "demo-train-03"])
        self.assertEqual([row["distance_to_nearest_center"] for row in details["selection_trace"]],
                         [12.0, 5.0])
        self.assertEqual(details["solver"], "kcenter_greedy")
        self.assertEqual(details["artifact_provenance"]["source_type"], "synthetic")

    def test_ties_and_full_and_empty_budgets(self):
        for token in self.artifacts["scene_embeddings"]:
            self.artifacts["scene_embeddings"][token] = [1.0]
        selected, details = self.select(len(self.remaining))
        self.assertEqual(selected, sorted(self.remaining))
        self.assertTrue(all(row["distance_to_nearest_center"] == 0 for row in details["selection_trace"]))
        self.assertEqual(self.select(0)[0], [])
        with self.assertRaises(ValueError):
            self.select(len(self.remaining) + 1)

    def test_stale_round_version_or_training_split_is_rejected(self):
        for field, invalid in [("round", 2), ("dataset_version", "other"),
                               ("labeled_ids", ["demo-train-02"])]:
            with self.subTest(field=field):
                original = self.artifacts[field]
                self.artifacts[field] = invalid
                with self.assertRaises(ValueError):
                    self.select(1)
                self.artifacts[field] = original

    def test_requires_complete_pool_and_common_finite_vectors(self):
        features = self.artifacts["scene_embeddings"]
        for token in ("demo-train-01", "demo-train-02"):
            removed = features.pop(token)
            with self.assertRaisesRegex(ValueError, "cover exactly"):
                self.select(1)
            features[token] = removed
        features["demo-val-01"] = [1]
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            self.select(1)
        del features["demo-val-01"]
        for vector in ([0, 1], [], [True], ["3"], [float("nan")], [float("inf")]):
            with self.subTest(vector=vector):
                features["demo-train-03"] = vector
                with self.assertRaises(ValueError):
                    self.select(1)

    def test_solver_and_aggregation_are_explicit(self):
        self.strategy["metric"] = "cosine"
        with self.assertRaises(ValueError):
            self.select(1)
        self.strategy["metric"] = "euclidean"
        self.artifacts["aggregation"] = ""
        with self.assertRaises(ValueError):
            self.select(1)


if __name__ == "__main__":
    unittest.main()
