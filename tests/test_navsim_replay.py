"""Small CPU tests for the cumulative NAVSIM sampler and holdout."""
import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "tools" / "navsim" / "replay_plan.py"
spec = importlib.util.spec_from_file_location("plan", path)
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class TestReplay(unittest.TestCase):
    def test_cumulative_coverage_and_independent_validation(self):
        blocks = [[("A_1_2", "a")],
                  [("A_3_4", "b"), ("X_5_6", "v1")],
                  [("X_7_8", "v2"), ("B_3_4", "c")]]
        p = plan.make_plan(blocks, {"A_1_2", "A_3_4", "X_5_6", "X_7_8"})
        self.assertEqual(p["anchor_default_val"], 1)
        self.assertEqual(p["val_drives"], ["X"])
        self.assertEqual(p["sizes"], [1, 2, 3])
        self.assertEqual([x[1] for x in p["val"]], ["v1", "v2"])
        self.assertEqual([x[2] for x in p["train"]], [0, 1, 2])
        for i, n in enumerate(p["sizes"]):
            ids = plan.order_for(n, 42, i)
            self.assertEqual(ids, plan.order_for(n, 42, i))
            self.assertEqual(sorted(ids), list(range(n)))

    def test_no_duplicate_token_or_empty_split(self):
        with self.assertRaises(ValueError):
            plan.make_plan([[("A_1_2", "a")], [("B_1_2", "a")]], {"B_1_2"})
        with self.assertRaises(ValueError):
            plan.make_plan([[("A_1_2", "a")]], {"A_1_2"})
        with self.assertRaises(ValueError):
            plan.make_plan([[("A_1_2", "a")], [("B_1_2", "v")]], {"B_1_2"})
