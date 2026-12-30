import unittest

from aplad.partial.diagnostics import freeze, measure, analyze
from framework.partial_demo import make_demo


class DiagnosticTests(unittest.TestCase):
    def test_protocol_and_repeats(self):
        rows, run = make_demo()
        plan = freeze(rows, 64, 64)
        losses = measure(plan, run)
        self.assertEqual(sum(len(v) for v in losses.values()) * 3, 576)
        report = analyze(plan, losses, 20)
        self.assertEqual(report['repeat_comparisons'], 64)
        self.assertLessEqual(report['worst_in_sample'], report['selected_mean'])
        self.assertGreaterEqual(report['best_in_sample'], report['selected_mean'])

    def test_signed_gains_and_frozen_subset(self):
        rows, _ = make_demo(n=4)
        plan = freeze(rows, 2, 2)
        d, m = [next(i for i, k in plan['selected'].items() if k == t) for t in 'DM']
        losses = {d: [dict(P=4, D=1, M=5), dict(P=4, D=6, M=3)],
                  m: [dict(P=4, D=9, M=5)]}
        result = analyze(plan, losses, 50)
        self.assertEqual(result['selected_mean'], 1)
        self.assertEqual(result['best_in_sample'], 1)
        self.assertEqual(result['worst_in_sample'], -3)
        self.assertEqual(result['strict_flip_fraction'], 1)
        self.assertEqual(result['both_negative_fraction'], 0.5)
        self.assertEqual(result['selected_minus_other'], 4)
        self.assertEqual(result['gap_spearman'], 1)
        losses[m][0].pop('D')
        with self.assertRaises(ValueError):
            analyze(plan, losses)

    def test_zero_step(self):
        rows, run = make_demo(n=6, step=0)
        plan = freeze(rows, 1, 2)
        result = analyze(plan, measure(plan, run, repeats=0))
        self.assertIsNone(result['gap_spearman'])
        self.assertEqual(result['best_in_sample'], 0)
        self.assertEqual(result['random_tail'], 1)
        self.assertEqual(result['selected_count'], 3)
