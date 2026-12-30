import unittest

from aplad.partial.training import TrainingPlan, replay_infos, task_losses


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.base = TrainingPlan.build(['old', 'd', 'm', 'dm', 'p'],
            [('old', 'D'), ('old', 'M')], [], 'm0sha')
        self.plan = TrainingPlan.build(self.base.pool, self.base.purchased,
            [('d', 'D'), ('m', 'M'), ('dm', 'D'), ('dm', 'M')], 'm0sha', self.base)

    def test_history_and_double_labels(self):
        self.assertEqual(self.plan.tasks('old'), {'D', 'M'})
        self.assertEqual(self.plan.tasks('dm'), {'D', 'M'})
        self.assertEqual(self.plan.tasks('p'), set())
        self.assertEqual(self.plan.added_cost(self.base, {'D': 2, 'M': 1}), 6)
        self.assertEqual(self.plan.added_cost(self.plan, {'D': 2, 'M': 1}), 0)

    def test_no_revocation_or_pool_change(self):
        with self.assertRaises(ValueError):
            TrainingPlan.build(self.base.pool, [], [], 'm0sha', self.base)
        with self.assertRaises(ValueError):
            TrainingPlan.build(['old'], self.base.purchased, [], 'other', self.base)

    def test_complete_planning_replay(self):
        shards = [[{'token': t} for t in self.base.pool[:1]],
                  [{'token': t} for t in self.base.pool[1:]]]
        self.assertEqual([r['token'] for r in replay_infos(self.plan, shards)], list(self.plan.pool))
        with self.assertRaises(ValueError):
            replay_infos(self.plan, shards[1:])
        with self.assertRaises(ValueError):
            replay_infos(self.plan, shards + shards[:1])

    def test_visible_subbatch_and_native_denominator(self):
        def planning(ids):
            self.assertEqual(ids, [0, 1, 2, 3, 4])
            return {'loss_plan': 7}
        def detection(ids):
            self.assertEqual(ids, [0, 1, 3])
            # Native valid-element reduction, deliberately unequal counts.
            return {'loss_det': (1 + 81 + 0) / (1 + 9 + 0)}
        def mapping(ids):
            self.assertEqual(ids, [0, 2, 3])
            return {'loss_map': 3}
        loss, audit = task_losses(self.plan, list(self.plan.pool), planning, detection, mapping)
        self.assertEqual(loss['loss_det'], 8.2)
        self.assertNotEqual(loss['loss_det'], (1 + 9) / 2)
        self.assertEqual(audit, {'P': 5, 'D': 3, 'M': 3})

    def test_absent_task_not_called(self):
        p = TrainingPlan.build(['p'], [], [], 'm0')
        def forbidden(ids):
            raise AssertionError('Hidden annotations were accessed')
        loss, audit = task_losses(p, ['p'], lambda ids: {'loss_plan': 1}, forbidden, forbidden)
        self.assertEqual(loss, {'loss_plan': 1})
        self.assertIsNone(audit['D'])

    def test_annotated_empty_is_not_missing(self):
        p = TrainingPlan.build(['empty'], [], [('empty', 'D')], 'm0')
        loss, audit = task_losses(p, ['empty'], lambda ids: {},
            lambda ids: {'negative_classification': 2}, lambda ids: {})
        self.assertEqual(loss['negative_classification'], 2)
        self.assertEqual(audit['D'], 1)


if __name__ == '__main__':
    unittest.main()
