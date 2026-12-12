import math
import unittest

from aplad.strategies.activead.incremental import rank_scenes


def frame(error=0, agents=()):
    return {"ego_prediction": [[0, 0]], "ego_recorded": [[error, 0]], "agents": list(agents)}


def agent(trajectory=((0, 0),), position=(0, 0), confidence=1, probabilities=(1,)):
    return {"trajectory": list(trajectory), "current_position": list(position),
            "confidence": confidence, "mode_probabilities": list(probabilities)}


class IncrementalScoringTests(unittest.TestCase):
    def test_raw_criteria_across_steps_agents_and_frames(self):
        observed = {
            "ego_prediction": [[0, 0], [1, 0]], "ego_recorded": [[3, 4], [1, 0]],
            "agents": [
                agent(((2, 0), (1, 0)), (0, 3), 0.5, (0.5, 0.5)),
                agent(((0, 0), (1, 0)), (2, 0), 0.49, (0.5, 0.5)),
                agent(((1, 0), (10, 0)), (3.01, 0), 0.9, (0.5, 0.5)),
            ],
        }
        # Closest accepted trajectory changes between steps. The low-confidence
        # near agent still contributes to AU, while the distant agent contributes only to SC.
        raw = rank_scenes({"s": [observed, frame()]})[0]["raw"]
        self.assertAlmostEqual(raw["de"], (5 + 0) / 2 / 2)
        self.assertAlmostEqual(raw["sc"], (math.exp(-1) + 1) / 2)
        self.assertAlmostEqual(raw["au"], (1 + math.e) * math.log(2) / 2)

    def test_pool_normalization_ranking_and_independent_weights(self):
        predictions = {
            "a": [frame()],
            "b": [frame(2, [agent(((2, 0),), (3, 0), probabilities=(0.5, 0.5))])],
            "c": [frame(4, [agent(probabilities=(0, 1))])],
        }
        self.assertEqual([r["scene_token"] for r in rank_scenes(predictions)], ["c", "b", "a"])
        rows = rank_scenes(predictions, alpha=2, beta=4)
        self.assertEqual([r["scene_token"] for r in rows], ["b", "c", "a"])
        self.assertAlmostEqual(rows[0]["normalized"]["de"], 0.5)
        self.assertAlmostEqual(rows[0]["normalized"]["sc"], math.exp(-2))
        self.assertAlmostEqual(rows[0]["normalized"]["au"], 1)
        self.assertAlmostEqual(rows[0]["score"], 0.5 + 2 * math.exp(-2) + 4)
        reordered = dict(reversed(list(predictions.items())))
        self.assertEqual(rank_scenes(reordered, alpha=2, beta=4), rows)

    def test_degenerate_pool_and_no_agents(self):
        self.assertEqual(rank_scenes({}), [])
        rows = rank_scenes({"z": [frame(3)], "a": [frame(3)]})
        self.assertEqual([r["scene_token"] for r in rows], ["a", "z"])
        for row in rows:
            self.assertEqual(row["raw"], {"de": 3, "sc": 0, "au": 0})
            self.assertEqual(row["normalized"], {"de": 0, "sc": 0, "au": 0})
            self.assertEqual(row["score"], 0)

    def test_rejects_bad_trajectory_probability_and_agent_provenance_fields(self):
        for key, invalid in (("mode_probabilities", []), ("mode_probabilities", [0.6, 0.3]),
                             ("mode_probabilities", [-0.1, 1.1]), ("confidence", 1.1),
                             ("confidence", True), ("trajectory", [[0, 0], [0, 0]]),
                             ("trajectory", [[0, 0, 0]]), ("current_position", [None, 0])):
            bad_agent = agent()
            bad_agent[key] = invalid
            with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                rank_scenes({"s": [frame(agents=[bad_agent])]})
        for record in ({"ego_prediction": [], "ego_recorded": [], "agents": []},
                       {"ego_prediction": [[0, 0]], "ego_recorded": [], "agents": []},
                       frame(float("nan")), frame(float("inf")), frame(agents=[{"gt_boxes": []}]),
                       dict(frame(), gt_agent_future=[])):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "scene s frame 0"):
                rank_scenes({"s": [record]})

    def test_rejects_invalid_pool_and_parameters(self):
        for predictions in ([], {"s": []}, {"s": {}}, {" ": [frame()]}):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                rank_scenes(predictions)
        for kwargs in ({"alpha": True}, {"beta": -2}, {"confidence_threshold": 2},
                       {"distance_threshold_m": -0.1}, {"alpha": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                rank_scenes({}, **kwargs)
