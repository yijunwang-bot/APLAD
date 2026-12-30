"""Dependency-light permission tests; real geometry acceptance runs on server4."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class Hidden(dict):
    def __getitem__(self, key):
        if key == 'anns':
            raise AssertionError('hidden annotations accessed')
        return super().__getitem__(key)


class Tests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((Path(__file__).resolve().parents[1]/'tools/navsim/workbook_targets.py').read_text())
        functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
        scene = SimpleNamespace(_build_ego_status=lambda row: SimpleNamespace(ego_pose=np.array(row['pose'])),
                                _build_annotations=lambda row: row['anns'])
        scope = dict(torch=torch, np=np, Scene=scene, StateSE2=lambda *p: np.array(p),
                     convert_absolute_to_relative_se2_array=lambda p, q: q-p)
        exec(compile(functions, 'workbook_targets.py', 'exec'), scope)
        self.targets, self.config = scope['targets'], scope['static_config']

    def test_static_config_removes_box_layers_before_generation(self):
        cfg = SimpleNamespace(bev_semantic_classes={1: ('polygon', []), 2: ('polygon', []),
            3: ('linestring', []), 4: ('box', [])}, num_bev_classes=7)
        self.config(cfg)
        self.assertEqual(cfg.num_bev_classes, 4)
        self.assertEqual(set(cfg.bev_semantic_classes), {1, 2, 3})

    def test_permissions_and_native_builder_dispatch(self):
        cfg = self.config(SimpleNamespace(bev_semantic_classes={1: ('polygon', []),
            2: ('polygon', []), 3: ('linestring', [])}))
        def agent(anns):
            return torch.tensor(anns), torch.tensor([True])
        builder = SimpleNamespace(_config=cfg, _compute_agent_targets=agent,
            _compute_bev_semantic_map=lambda annotations, api, ego: torch.tensor([[api]]))
        frames = [dict(pose=[i, 0, 0], anns=[1], map_location='city') for i in range(3)]
        for permission in ('P', 'D', 'M', 'DM'):
            guarded = frames if 'D' in permission else [Hidden(r) for r in frames]
            def maps(name):
                self.assertIn('M', permission)
                return 3
            result = self.targets(guarded, 1, 2, permission, builder, maps)
            self.assertEqual('agent_states' in result, 'D' in permission)
            self.assertEqual('bev_semantic_map' in result, 'M' in permission)
            self.assertEqual(result['trajectory'].shape, (2, 3))

    def test_reject_incomplete_window(self):
        with self.assertRaises(ValueError):
            self.targets([], 4, 8, 'P', None, None)


if __name__ == '__main__':
    unittest.main()
