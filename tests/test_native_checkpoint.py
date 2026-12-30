import copy
import importlib.util
import os
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

source = Path(os.environ.get('NATIVE_CHECKPOINT_TEST_SOURCE',
    str(Path(__file__).resolve().parents[1]/'tools/vad_partial/native_checkpoint.py')))
spec = importlib.util.spec_from_file_location('native_checkpoint', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@unittest.skipIf(torch is None, 'Requires the verified server PyTorch environment')
class Tests(unittest.TestCase):
    def fixture(self):
        return dict(meta=dict(epoch=1, iter=704, seed=42),
                    state_dict=dict(weight=torch.ones(2, 3)),
                    optimizer=dict(state={0: dict(step=torch.tensor(704.),
                        exp_avg=torch.zeros(2, 3), exp_avg_sq=torch.ones(2, 3))},
                        param_groups=[dict(params=[0], lr=0.0002)]))

    def test_complete_checkpoint_and_resume_boundary(self):
        result = module.inspect_document(self.fixture(), 1, 704)
        self.assertTrue(result['model_and_optimizer_finite'])
        self.assertEqual(result['explicit_rng_snapshot_keys'], [])
        self.assertFalse(result['exact_resume_certified'])

    def test_reject_incomplete_epoch_or_optimizer(self):
        for field in ('epoch', 'iter'):
            document = self.fixture()
            document['meta'][field] -= 1
            with self.assertRaises(AssertionError):
                module.inspect_document(document, 1, 704)
        document = self.fixture()
        document['optimizer']['state'][0]['step'] = torch.tensor(703.)
        with self.assertRaises(AssertionError):
            module.inspect_document(document, 1, 704)

    def test_reject_nonfinite_weights_or_moments(self):
        for part in ('model', 'optimizer'):
            document = self.fixture()
            target = document['state_dict']['weight'] if part == 'model' else \
                     document['optimizer']['state'][0]['exp_avg']
            target[0, 0] = float('nan')
            with self.assertRaises(AssertionError):
                module.inspect_document(document, 1, 704)

    def test_reject_missing_or_duplicate_optimizer_parameters(self):
        original = self.fixture()
        for params in ([], [0, 0]):
            document = copy.deepcopy(original)
            document['optimizer']['param_groups'][0]['params'] = params
            with self.assertRaises(AssertionError):
                module.inspect_document(document, 1, 704)


if __name__ == '__main__':
    unittest.main()
