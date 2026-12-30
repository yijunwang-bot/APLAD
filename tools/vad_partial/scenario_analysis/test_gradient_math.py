"""Test diagnostic algebra locally without importing the remote VAD environment."""
import ast
from pathlib import Path
import unittest
import numpy as np
import itertools


source = ast.parse(Path(__file__).with_name('gradient_diagnosis.py').read_text())
functions = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in ('family', 'dot', 'geometry')]
scope = {'itertools': itertools}
exec(compile(ast.Module(body=functions, type_ignores=[]), '<diagnostic-math>', 'exec'), scope)


class Array(np.ndarray):
    def double(self):
        return self.astype(np.float64)


def tensor(values):
    return np.array(values, dtype=float).view(Array)


class GradientMathTests(unittest.TestCase):
    def test_task_mapping(self):
        self.assertEqual(scope['family']('d1.loss_map_pts'), 'map')
        self.assertEqual(scope['family']('d0.loss_cls'), 'det')
        self.assertEqual(scope['family']('loss_traj'), 'motion')
        self.assertEqual(scope['family']('loss_plan_col'), 'plan')
        with self.assertRaises(ValueError):
            scope['family']('unknown')

    def test_conflict_and_sweep(self):
        grads = dict(plan=[tensor([1., 0.])], det=[tensor([-2., 0.])],
                     map=[None], motion=[None])
        result = scope['geometry'](grads, [0])
        self.assertEqual(result['cosines']['plan__det'], -1.)
        self.assertEqual(result['auxiliary_scale_sweep']['1']['plan_projection_ratio'], -1.)
        self.assertEqual(result['auxiliary_scale_sweep']['0']['plan_projection_ratio'], 1.)
        self.assertIsNone(result['cosines']['plan__map'])

    def test_shared_scope_and_clipping(self):
        grads = {k: [tensor([100.]), tensor([3.])] for k in ('plan', 'det', 'map', 'motion')}
        result = scope['geometry'](grads, [1])
        self.assertEqual(result['norms']['plan'], 3.)
        self.assertEqual(result['cosines']['plan__det'], 1.)
        result = scope['geometry'](grads, [0])
        self.assertAlmostEqual(result['auxiliary_scale_sweep']['1']['global_clip35_factor'], 35/400)


if __name__ == '__main__':
    unittest.main()
