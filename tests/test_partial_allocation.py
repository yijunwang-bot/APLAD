import itertools
import random
import unittest
from collections import Counter

from aplad.partial.allocation import allocate


class PartialAllocationTests(unittest.TestCase):
    def test_full_coverage_uses_relative_advantage(self):
        scores = {"turn": (0.725, 0.375), "fork": (0.280, 0.665)}
        self.assertEqual(allocate(scores, 1, 1), {"turn": "D", "fork": "M"})
        scores = {"a": (0.9, 0.8), "b": (0.1, 0.7)}
        self.assertEqual(allocate(scores, 1, 1), {"a": "D", "b": "M"})

    def test_joint_can_improve_over_two_stage_ranking(self):
        scores = {"a": (10, 0), "b": (9, 1), "c": (0, 8)}
        self.assertEqual(allocate(scores, 1, 1, mode="AA"), {"a": "D", "b": "M"})
        self.assertEqual(allocate(scores, 1, 1), {"a": "D", "c": "M"})

    def test_joint_matches_exhaustive_search_for_signed_gains(self):
        rng = random.Random(123)
        for n in range(7):
            scores = {str(i): (rng.randint(-3, 3), rng.randint(-3, 3)) for i in range(n)}
            best = {}
            for tasks in itertools.product("DM-", repeat=n):
                counts = tasks.count("D"), tasks.count("M")
                gain = sum(scores[key][task == "M"] for key, task in zip(scores, tasks)
                           if task != "-")
                best[counts] = max(gain, best.get(counts, gain))
            for (d, m), optimum in best.items():
                chosen = allocate(scores, d, m)
                self.assertEqual(Counter(chosen.values()), Counter("D" * d + "M" * m))
                self.assertEqual(sum(scores[key][task == "M"] for key, task in chosen.items()),
                                 optimum)

    def test_ablation_controls_and_seeded_ties(self):
        scores = {str(i): (i % 3, i % 2) for i in range(30)}
        reversed_scores = dict(reversed(list(scores.items())))
        selected = {}
        for mode in ("RR", "RA", "AR", "AA", "joint"):
            chosen = allocate(scores, 6, 4, mode=mode, seed=7)
            self.assertEqual(Counter(chosen.values()), Counter(D=6, M=4))
            self.assertEqual(chosen, allocate(reversed_scores, 6, 4, mode=mode, seed=7))
            selected[mode] = set(chosen)
        self.assertEqual(selected["RR"], selected["RA"])
        self.assertEqual(selected["AR"], selected["AA"])
        self.assertEqual(selected["AA"], {s for s in scores if scores[s][0] == 2})
        self.assertNotEqual(selected["RR"], selected["AA"])

    def test_invalid_input(self):
        for scores in (None, {"": (1, 2)}, {"a": [0.0]}, {"a": (0, float("nan"))},
                       {"a": (float("inf"), 1)}, {"a": (True, 1)}):
            with self.assertRaises(ValueError):
                allocate(scores, 0, 0)
        for d, m in [(1, 1), (-1, 0), (1.0, 0), (0, False)]:
            with self.assertRaises(ValueError):
                allocate({"a": (1, 1)}, d, m)
        with self.assertRaises(ValueError):
            allocate({}, 0, 0, mode="bad")


if __name__ == "__main__":
    unittest.main()
