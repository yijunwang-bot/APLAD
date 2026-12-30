import unittest
import numpy as np
from analyze import classify, paired_ci


def info(names=(), xy=(), offsets=None, mask=None, velocity=None, command=(0, 0, 1)):
    n = len(names)
    return dict(gt_names=np.array(names), gt_boxes=np.pad(np.array(xy).reshape(n, 2), ((0, 0), (0, 5))),
                gt_agent_fut_trajs=np.zeros((n, 12)) if offsets is None else offsets,
                gt_agent_fut_masks=np.ones((n, 6)) if mask is None else mask,
                gt_velocity=np.zeros((n, 2)) if velocity is None else velocity,
                gt_ego_fut_trajs=np.zeros((6, 2)), gt_ego_fut_cmd=command)


class ClassifyTests(unittest.TestCase):
    def test_empty_and_turn(self):
        self.assertEqual(classify(info())['type'], 'straight_without_near_dynamic')
        self.assertEqual(classify(info(command=(1, 0, 0)))['type'], 'turn_without_near_dynamic')

    def test_parked_not_dynamic(self):
        self.assertFalse(classify(info(['car'], [(0, 4)]))['high_interaction'])

    def test_lead_and_vru(self):
        self.assertEqual(classify(info(['car'], [(0, 4)], velocity=[[0, 2]]))['type'], 'moving_lead_candidate')
        self.assertEqual(classify(info(['pedestrian'], [(2, 3)], velocity=[[1, 0]]))['type'], 'vru_near_path')

    def test_future_masks_and_offsets(self):
        offsets = np.tile([-2., 0.], (1, 6, 1))
        self.assertTrue(classify(info(['car'], [(12, 2)], offsets=offsets))['high_interaction'])
        self.assertFalse(classify(info(['car'], [(12, 2)], offsets=offsets, mask=np.zeros((1, 6))))['high_interaction'])

    def test_bootstrap_constant(self):
        result = paired_ci(np.ones((4, 2)), np.zeros((4, 2)), ['a', 'a', 'b', 'b'])
        self.assertEqual(result['ci95'], [[1., 1.], [1., 1.]])


if __name__ == '__main__':
    unittest.main()
