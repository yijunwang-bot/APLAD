import unittest

from aplad.strategies.activead import select_initial


def scene(token, env="DS", left=0, right=0, speed=0):
    return {"scene_token": token, "activead": {"environment": env, "left_count": left,
            "right_count": right, "mean_speed_mps": speed}}


class EgoDiversityTests(unittest.TestCase):
    def test_table_four_first_level_counts_at_default_gamma(self):
        # Table 4 gives weather-group sizes, but not their joint breakdown by
        # command. Synthetic all-straight scenes check level one only.
        sizes = {"DS": 491, "DR": 125, "NS": 71, "NR": 13}
        scenes = [scene("%s-%03d" % (env, i), env=env)
                  for env, count in sizes.items() for i in range(count)]
        _, audit = select_initial(scenes, 70)
        counts = {env: stats["selected"] for env, stats in audit["environments"].items()}
        self.assertEqual(counts, {"DS": 34, "DR": 17, "NS": 13, "NR": 6})

    def test_two_level_hand_calculation(self):
        scenes = ([scene("l%d" % i, left=5, speed=i) for i in range(4)]
                  + [scene("s%d" % i, speed=i) for i in range(5)]
                  + [scene("r%d" % i, env="DR", right=5, speed=i) for i in range(4)])
        # Sizes 9:4 give square-root weights 3:2 and quotas 3:2 for five seats.
        # In DS the weights 2:sqrt(5) divide three seats as 1 left, 2 straight.
        ids, audit = select_initial(scenes, 5)
        self.assertEqual(ids, ["l2", "s1", "s3", "r1", "r3"])
        self.assertEqual((audit["pool"], audit["selected"]), (13, 5))
        ds = audit["environments"]["DS"]
        self.assertEqual((ds["pool"], ds["selected"]), (9, 3))
        self.assertEqual(ds["commands"]["L"], {"pool": 4, "selected": 1})
        self.assertEqual(ds["commands"]["S"], {"pool": 5, "selected": 2})
        self.assertEqual(audit["environments"]["DR"]["commands"]["R"]["selected"], 2)
        self.assertEqual(audit["environments"]["NR"]["pool"], 0)
        self.assertEqual((ids, audit), select_initial(reversed(scenes), 5))

    def test_threshold_boundaries(self):
        scenes = [scene("left", left=5, right=3), scene("right", left=3, right=5),
                  scene("ls", left=4), scene("rs", right=4),
                  scene("both", left=4, right=4), scene("also-both", left=5, right=4)]
        ids, audit = select_initial(scenes, len(scenes))
        self.assertEqual(ids, ["left", "right", "also-both", "both", "ls", "rs"])
        commands = audit["environments"]["DS"]["commands"]
        self.assertEqual({k: c["pool"] for k, c in commands.items()},
                         {"L": 1, "R": 1, "O": 2, "S": 2})
        ids, audit = select_initial(scenes, len(scenes), command_threshold=6)
        self.assertEqual(audit["environments"]["DS"]["commands"]["S"]["selected"], 6)

    def test_capacity_redistribution_and_budget_extremes(self):
        scenes = [scene("rare", env="NR"), scene("left", left=5)]
        scenes += [scene("s%d" % i, speed=i) for i in range(6)]
        ids, audit = select_initial(scenes, 7, gamma=0)
        # Uniform group weights would overbook NR, and then DS-left, without caps.
        self.assertEqual(audit["environments"]["DS"]["commands"]["S"]["selected"], 5)
        self.assertEqual(len(set(ids)), 7)
        self.assertIn("rare", ids)
        self.assertIn("left", ids)
        self.assertEqual(select_initial([], 0)[0], [])
        self.assertEqual(select_initial(scenes, 0)[0], [])
        self.assertEqual(set(select_initial(scenes, len(scenes))[0]),
                         {s["scene_token"] for s in scenes})
        with self.assertRaises(ValueError):
            select_initial(scenes, len(scenes) + 1)

    def test_remainders_speed_ties_and_order(self):
        # Environment and command remainders tie. Three same-speed L records
        # are ordered by token, giving the median token as representative.
        scenes = [scene("l-" + s, left=5) for s in "cba"]
        scenes += [scene("r" + str(i), right=5) for i in range(3)]
        scenes += [scene("n" + str(i), env="NS") for i in range(6)]
        ids, audit = select_initial(scenes, 1)
        self.assertEqual(ids, ["l-b"])
        self.assertEqual((ids, audit), select_initial(reversed(scenes), 1))
        # Perturb speed order relative to tokens to detect token-only ordering.
        scenes = [scene("a", speed=7), scene("b", speed=2), scene("c", speed=15)]
        self.assertEqual(select_initial(scenes, 1)[0], ["a"])

    def test_rejects_invalid_inputs_even_at_zero_budget(self):
        bad = [None, {}, {"scene_token": "x"}, scene(" "), scene("x", env="rain"),
               scene("x", speed=float("nan")), scene("x", speed=float("inf")),
               scene("x", speed=-1), scene("x", speed=True), scene("x", left=-1),
               scene("x", left=True), scene("x", right=3.5)]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                select_initial([item], 0)
        with self.assertRaises(ValueError):
            select_initial([scene("x"), scene("x", env="NR")], 0)
        for kwargs in [{"budget": True}, {"budget": -1}, {"budget": 0, "gamma": -0.1},
                       {"budget": 0, "gamma": float("nan")}, {"budget": 0, "gamma": True},
                       {"budget": 0, "command_threshold": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_initial([], **kwargs)
