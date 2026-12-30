import importlib.util
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from aplad.partial.training import TrainingPlan

spec = importlib.util.spec_from_file_location('partial_v2_runtime',
    Path(__file__).resolve().parents[1]/'tools/vad_partial/partial_v2_runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class RuntimeTests(unittest.TestCase):
    def test_restore_optimizer_scheduler_rng_and_parameters(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        for parameter in model.parameters():
            optimizer.state[parameter] = dict(step=torch.tensor(3.),
                exp_avg=torch.ones_like(parameter), exp_avg_sq=torch.full_like(parameter, 2))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20)
        policy = dict(parent='M0', pool=['old', 'new'], purchased=[['old', 'D'], ['new', 'M']])
        original = {k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'resume.pth'
            runtime.save_checkpoint(checkpoint, model, optimizer, scheduler, policy, 2, 7)
            expected = (random.random(), np.random.rand(), torch.rand(1))
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            optimizer.state.clear()
            counters = runtime.resume(checkpoint, model, optimizer, scheduler, policy)
            self.assertEqual(counters, (2, 7))
            self.assertTrue(all(torch.equal(original[k], v) for k, v in model.state_dict().items()))
            self.assertEqual(len(optimizer.state), 2)
            self.assertTrue(all(torch.equal(v['exp_avg'], torch.ones_like(k)) for k, v in optimizer.state.items()))
            self.assertEqual(random.random(), expected[0])
            self.assertEqual(np.random.rand(), expected[1])
            torch.testing.assert_close(torch.rand(1), expected[2])
            with self.assertRaises(ValueError):
                runtime.resume(checkpoint, model, optimizer, scheduler, dict(policy, parent='other'))

    def test_wrong_m0_and_excess_cpu_rejected(self):
        plan = TrainingPlan.build(['a'], [], [], 'incorrect-hash')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'m0.pth'
            path.write_bytes(b'fixture, not a model')
            with patch.object(runtime.os, 'sched_getaffinity', return_value=set(range(10)), create=True):
                with self.assertRaises(ValueError):
                    runtime.protocol(plan, path, {})
            with patch.object(runtime.os, 'sched_getaffinity', return_value=set(range(11)), create=True):
                with self.assertRaises(RuntimeError):
                    runtime.protocol(plan, path, {})


if __name__ == '__main__':
    unittest.main()
