import math
import unittest
from collections import Counter

from aplad.navsim_initial import classify, select_initial


def rows(group, count):
    return [dict(log_name=group, token=str(i), speed=i, group=group) for i in range(count)]


class NavsimInitialTests(unittest.TestCase):
    def test_wraparound_and_stop_precedence(self):
        self.assertEqual(classify([3, 5], [3.13, -3.13]), ("straight", 4))
        self.assertEqual(classify([3, 5], [3, -2.9]), ("turn", 4))
        self.assertEqual(classify([0, 5], [3, -2.9]), ("stop", 2.5))
        with self.assertRaises(ValueError):
            classify([3], [math.nan])

    def test_coverage_sqrt_and_speed_quantiles(self):
        pool = rows("straight", 16) + rows("turn", 4) + rows("stop", 1)
        chosen = select_initial(pool[::-1], 9)
        self.assertEqual(Counter(x["group"] for x in chosen), dict(straight=5, turn=3, stop=1))
        self.assertEqual([x["speed"] for x in chosen[:5]], [1, 4, 8, 11, 14])
        self.assertIs(chosen[0], pool[1])
        self.assertEqual(select_initial(pool, len(pool)), pool)
        with self.assertRaises(ValueError):
            select_initial(pool, 2)

    def test_capacity_redistribution_and_duplicate_keys(self):
        pool = rows("turn", 2) + rows("straight", 30)
        self.assertEqual(len(select_initial(pool, 31)), 31)
        with self.assertRaises(ValueError):
            select_initial(pool + pool[:1], 3)
        with self.assertRaises(ValueError):
            select_initial(pool, 33)
