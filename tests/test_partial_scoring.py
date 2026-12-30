import json
import math
import unittest

from aplad.partial.scoring import (
    _combine, ade, aligned_uncertainty, bald, score_pool,
)


def task(uncertainty, planning, cognitive):
    return {"uncertainty": uncertainty, "planning": planning, "cognitive": cognitive}


class ScoringTests(unittest.TestCase):
    def test_proposal_examples(self):
        for args, expected in [
            ((.80, .60, .90, .80), .725),
            ((.80, .90, .20, .60), .375),
            ((.60, .80, .25, .40), .280),
            ((.60, .20, .95, .95), .665),
        ]:
            self.assertAlmostEqual(_combine(*args)["score"], expected)

    def test_pooled_and_taskwise_ranking_signed_audit(self):
        rows = {
            "a": {"ade": 0, "D": task(.2, [-2, -1, 1, 2], [1] * 4),
                  "M": task(.01, [-1] * 4, [0] * 4)},
            "b": {"ade": 4, "D": task(.2, [1] * 4, [3] * 4),
                  "M": task(0, [0] * 4, [2] * 4)},
        }
        scored = score_pool(rows)
        self.assertEqual(scored, score_pool(dict(reversed(list(rows.items())))))
        json.dumps(scored, allow_nan=False)
        a, b = scored["a"], scored["b"]
        self.assertEqual((a["q"], b["q"]), (0, 1))
        self.assertEqual((a["D"]["h"], a["M"]["h"]), (.75, 1))
        self.assertEqual(a["M"]["planning_rank"], .625)
        self.assertEqual(b["D"]["planning_rank"], .625)
        self.assertEqual(b["M"]["planning_rank"], 0)
        self.assertEqual(b["M"]["cognitive_rank"], 1)
        self.assertEqual(a["D"]["planning_mean"], 0)
        self.assertAlmostEqual(a["D"]["planning_rms"], math.sqrt(2.5))
        self.assertEqual(a["D"]["planning_negative_fraction"], .5)
        self.assertEqual(a["M"]["planning_negative_fraction"], 1)
        self.assertEqual(a["D"]["planning"], [-2, -1, 1, 2])
        self.assertEqual(a["D"]["score"], .46875)

    def test_ade_and_aligned_bald(self):
        self.assertEqual(ade([(0, 0), (1, 1)], [(3, 4), (1, 1)]), 2.5)
        self.assertEqual(bald([[.4, .6]] * 3), 0)
        draws = [[[1, 0], [1, 0]], [[0, 1], [1, 0]]]
        self.assertAlmostEqual(aligned_uncertainty("D", draws)["uncertainty"], math.log(2) / 2)
        self.assertAlmostEqual(aligned_uncertainty("M", draws)["uncertainty"], .9 * math.log(2))
        self.assertEqual(aligned_uncertainty("D", [[], []]),
                         {"uncertainty": 0, "empty_detection": True})

    def test_invalid_alignment_and_blind_inputs(self):
        with self.assertRaises(ValueError):
            ade([(1, 2)], [(0, 0), (1, 2)])
        for draws in ([[.5, .5]], [[.7, .5], [.4, .6]], [[0, 1], [0, 1, 0]]):
            with self.assertRaises(ValueError):
                bald(draws)
        with self.assertRaises(ValueError):
            aligned_uncertainty("M", [[], []])
        with self.assertRaises(ValueError):
            aligned_uncertainty("D", [[[1, 0]], []])
        valid = task(0, [0], [0])
        for invalid in (dict(valid, gt_boxes=[]), task(0, [1], [1, 2]),
                        task(-1, [0], [0]), task(0, [math.inf], [0]),
                        dict(task(0, [0], [2]), empty_detection=True)):
            with self.assertRaises(ValueError):
                score_pool({"s": {"ade": 0, "D": invalid, "M": valid}})
