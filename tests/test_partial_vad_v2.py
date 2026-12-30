"""Torch-level adapter contract tests; not a real VAD equivalence certificate."""
import importlib.util
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest('Run adapter tests in the existing pytorch Conda environment')

from aplad.partial.training import TrainingPlan

spec = importlib.util.spec_from_file_location('partial_v2',
    Path(__file__).resolve().parents[1] / 'tools/vad_partial/partial_v2.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class Forbidden:
    def __getattribute__(self, name):
        raise AssertionError('Hidden target was accessed: ' + name)


class Boxes:
    def __init__(self, n):
        self.tensor = torch.zeros(n, 9)
        self.gravity_center = torch.zeros(n, 3)


class Head:
    fut_ts = 6
    map_gt_shift_pts_pattern = 'v0'
    map_num_pts_per_gt_vec = 20

    def __init__(self):
        self.loss_traj = torch.nn.L1Loss()
        self.loss_traj_cls = torch.nn.L1Loss()
        self.calls = []

    def loss_single(self, cls, bbox, traj, mode, boxes, labels, attrs):
        self.calls.append(('D', [len(x) for x in labels]))
        n = [len(x) for x in labels]
        numerator = sum(cls[i].sum() * count for i, count in enumerate(n))
        loss = numerator / max(sum(n), 1)
        return loss, loss, loss * 0, loss * 0

    def map_loss_single(self, cls, bbox, pts, boxes, labels, shifted):
        self.calls.append(('M', [len(x) for x in labels]))
        return (cls.sum(),) * 5


class AdapterTests(unittest.TestCase):
    def run_case(self, tasks):
        tokens = [str(i) for i in range(len(tasks))]
        plan = TrainingPlan.build(tokens, [],
            [(token, task) for token, active in zip(tokens, tasks) for task in active], 'M0')
        h = Head()
        value = torch.arange(1., len(tasks) + 1).reshape(1, len(tasks), 1).requires_grad_()
        pred = {k: value for k in ('all_cls_scores', 'all_bbox_preds', 'all_traj_preds',
            'all_traj_cls_scores', 'map_all_cls_scores', 'map_all_bbox_preds', 'map_all_pts_preds')}
        boxes = [Boxes(1 + i * 8) if 'D' in task else Forbidden() for i, task in enumerate(tasks)]
        labels = [torch.zeros(1 + i * 8, dtype=torch.long) if 'D' in task else Forbidden()
                  for i, task in enumerate(tasks)]
        maps = [Forbidden() for _ in tasks]
        map_labels = [torch.empty(0, dtype=torch.long) if 'M' in task else Forbidden() for task in tasks]
        out, audit = adapter.losses(h, plan, tokens, pred, boxes, labels, maps, map_labels,
            None, None, None, lambda *args: {'loss_plan': value.sum()})
        return h, value, out, audit

    def test_mixed_masks_dual_labels_and_gradient(self):
        h, value, out, audit = self.run_case(['D', 'D', 'M', 'DM', ''])
        self.assertEqual(h.calls, [('D', [1, 9, 25]), ('M', [0, 0])])
        expected = (1 + 2 * 9 + 4 * 25) / 35
        self.assertAlmostEqual(out['loss_cls'].item(), expected, places=6)
        out['loss_cls'].backward()
        torch.testing.assert_close(value.grad.flatten(), torch.tensor([1/35, 9/35, 0., 25/35, 0.]))
        self.assertEqual(audit, {'P': 5, 'D': 3, 'M': 2})

    def test_plan_only_never_reads_hidden_targets(self):
        h, value, out, audit = self.run_case(['', ''])
        self.assertEqual(h.calls, [])
        out['loss_plan'].backward()
        torch.testing.assert_close(value.grad, torch.ones_like(value))

    def test_all_open_matches_same_native_batched_call(self):
        h, value, out, audit = self.run_case(['DM', 'DM'])
        expected = (value[0, 0].sum() + value[0, 1].sum() * 9) / 10
        torch.testing.assert_close(out['loss_cls'], expected)
        self.assertEqual(h.calls, [('D', [1, 9]), ('M', [0, 0])])


if __name__ == '__main__':
    unittest.main()
