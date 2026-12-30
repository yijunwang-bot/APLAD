import unittest

from framework.partial_demo import make_demo


class SyntheticProtocolTests(unittest.TestCase):
    def test_zero_step_leaves_both_responses_and_validation_unchanged(self):
        rows, run = make_demo(n=4, step=0)
        losses = set()
        for key, row in rows.items():
            for task in ("D", "M"):
                self.assertEqual(row[task]["planning"], [0.0] * 4)
                self.assertEqual(row[task]["cognitive"], [0.0] * 4)
            for task in ("P", "D", "M"):
                losses.add(run(key, task, 19))
        self.assertEqual(len(losses), 1)

    def test_arm_order_and_previous_updates_cannot_change_another_arm(self):
        rows, run = make_demo(n=8, seed=4)
        key = next(iter(rows))
        first = {task: run(key, task, 0) for task in ("P", "D", "M")}
        self.assertEqual(len(set(first.values())), 3)
        self.assertNotEqual(first["P"], run(key, "P", 1))
        again, fresh = make_demo(n=8, seed=4)
        self.assertEqual(rows, again)
        for task in reversed(first):
            self.assertEqual(first[task], run(key, task, 0))
            self.assertEqual(first[task], fresh(key, task, 0))
        with self.assertRaises(ValueError):
            run(key, "DM", 0)

    def test_scoring_uses_fresh_weights_for_each_hypothesis(self):
        rows, _ = make_demo(n=8)
        # Four sampled binary labels yield at most two distinct response pairs.
        counts = []
        for row in rows.values():
            for task in ("D", "M"):
                pairs = set(zip(row[task]["planning"], row[task]["cognitive"]))
                self.assertLessEqual(len(pairs), 2)
                counts.append(len(pairs))
        self.assertIn(2, counts)
