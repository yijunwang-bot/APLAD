"""CPU-only device policy checks; no real GPU or subprocess launch."""
import unittest
from unittest.mock import patch
import gpu_check as g


class Policy(unittest.TestCase):
    def setUp(self):
        p=patch.object(g.Path, 'cwd', return_value=g.Path('/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213'))
        p.start()
        self.addCleanup(p.stop)

    def test_training_cards_unchanged(self):
        self.assertEqual(g.eligible(), ('1','6','7'))

    def test_ti_for_evaluation_only(self):
        for i in ('2','3','4','5'):
            self.assertIn(i, g.eligible(evaluation=True))
            with self.assertRaises(ValueError):
                g.available(i)

    def test_busy_evaluation_card_refused(self):
        with patch.object(g,'idle',return_value=set()):
            self.assertIsNone(g.available('2',evaluation=True))

    def test_idle_evaluation_card_checked_twice(self):
        with patch.object(g,'idle',return_value={'2'}) as idle, \
             patch.object(g.time,'sleep'), patch.object(g,'query',return_value=[['2','UUID']]):
            self.assertEqual(g.available('2',evaluation=True),'UUID')
            self.assertEqual(idle.call_count,2)


if __name__=='__main__':
    unittest.main()
