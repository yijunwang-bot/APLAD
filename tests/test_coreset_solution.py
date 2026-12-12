import unittest
from pathlib import Path

from aplad.config import read_json
from aplad.strategies.coreset_solution import coreset_solution_update


ROOT = Path(__file__).resolve().parents[1]


class CoreSetSolutionTests(unittest.TestCase):
    def setUp(self):
        self.strategy = read_json(ROOT / "configs/strategies/coreset_gurobi.json")
        self.artifact = {
            "schema_version": 1, "dataset_version": "test", "round": 1,
            "labeled_ids": ["c"], "checkpoint_id": "fixture", "source_type": "synthetic",
            "aggregation": "synthetic scene vectors", "upstream_commit": self.strategy["upstream_commit"],
            "row_scene_tokens": ["b", "c", "a"], "solution_text": "# Solution for model k-center\n"
            "x_2,2 1\nz_1 0\ny_2 9.9999999e-1\ny_0 -1e-9\ny_1 1\n",
        }

    def select(self, artifact, budget=1):
        return coreset_solution_update(self.strategy, {"version": "test"}, 1, {"c"}, {"a", "b"}, budget,
                                       42, artifact)

    def test_import_real_format_with_shuffled_rows_and_tolerant_binary_values(self):
        selected, details = self.select(self.artifact)
        self.assertEqual(selected, ["a"])
        self.assertEqual(details["center_indices"], [1, 2])
        self.assertEqual(details["artifact_provenance"]["row_scene_tokens"], ["b", "c", "a"])

    def test_zero_budget_can_preserve_all_centers(self):
        selected, _ = self.select(dict(self.artifact, solution_text="y_0 0\ny_1 1\ny_2 0"), budget=0)
        self.assertEqual(selected, [])

    def test_reject_malformed_or_inconsistent_centers(self):
        for solution in ("y_0 1\ny_1 0\ny_2 1", "y_0 1\ny_1 1\ny_2 1", "y_0 1\ny_1 1",
                         "y_0 0\ny_0 1\ny_1 1\ny_2 1", "y_0 2\ny_1 1\ny_2 1",
                         "y_0 nan\ny_1 1\ny_2 1", "y_0 0\ny_1 1\ny_3 1",
                         "y_0 0\ny_1 0.6\ny_2 1", "y_0 0\ny_1\ny_2 1"):
            with self.subTest(solution=solution), self.assertRaises(ValueError):
                self.select(dict(self.artifact, solution_text=solution))

    def test_reject_mixed_rows_stale_state_and_bad_budget(self):
        for field, value in [("row_scene_tokens", ["a", "b", "b"]), ("row_scene_tokens", ["a", "b", "val"]),
                              ("dataset_version", "other"), ("round", 2), ("labeled_ids", []),
                              ("source_type", "model_inference"), ("upstream_commit", "f" * 40)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.select(dict(self.artifact, **{field: value}))
        with self.assertRaises(ValueError):
            self.select(self.artifact, budget=True)
