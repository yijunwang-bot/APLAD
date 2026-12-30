import unittest
from collections import Counter

from framework.strategies.navsim_masks import check_masks, make_masks


class NavsimMaskTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"log_name": str(i // 2), "token": str(i % 2)} for i in range(100)]

    def test_equal_task_counts_but_different_coverage(self):
        masks = make_masks(self.rows)
        check_masks(self.rows, masks)
        self.assertEqual(Counter(masks["R"]), {"D": 50, "M": 50})
        self.assertEqual(Counter(masks["H"]), {"DM": 50, "P": 50})
        for arm, label in [("P", "P"), ("D", "D"), ("M", "M"), ("F", "DM")]:
            self.assertEqual(masks[arm], [label] * 100)

    def test_masks_follow_scene_keys_after_reordering(self):
        forward = make_masks(self.rows, 13)
        backward = make_masks(self.rows[::-1], 13)
        for arm in ("R", "H"):
            self.assertEqual(forward[arm], backward[arm][::-1])
            self.assertNotEqual(forward[arm], make_masks(self.rows, 14)[arm])

    def test_reject_bad_input_or_wrong_budget(self):
        for bad in ([], self.rows[:-1], self.rows[:1] * 2, [{}, {}]):
            with self.assertRaises(ValueError):
                make_masks(bad)
        masks = make_masks(self.rows)
        for arm, labels in [("R", ["D"] * 100), ("H", masks["R"]),
                            ("P", ["P"] * 99), ("X", [])]:
            with self.assertRaises(ValueError):
                check_masks(self.rows, {**masks, arm: labels})
