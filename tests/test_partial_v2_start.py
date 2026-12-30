import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/vad_partial'))
import partial_v2_start as start


class StartTests(unittest.TestCase):
    def test_fresh_and_resume_without_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m0 = root/'m0.pth'
            source = torch.nn.Linear(2, 1)
            torch.save(source.state_dict(), m0)
            ann = root/'annotation.fixture'
            ann.write_text('not used as real annotations in this unit test')
            request = dict(pool=['old', 'new'], history=[['old', 'D'], ['old', 'M']],
                purchases=[['new', 'D'], ['new', 'M']],
                parent=hashlib.sha256(m0.read_bytes()).hexdigest(), checkpoint=str(m0),
                annotation_files=[str(ann)], config=dict(batch=2, epochs=20))

            def model_factory(path):
                model = torch.nn.Linear(2, 1)
                model.load_state_dict(torch.load(path, weights_only=True))
                return model

            optimizer = lambda m, c: torch.optim.AdamW(m.parameters(), lr=0.0002)
            scheduler = lambda o, c: torch.optim.lr_scheduler.CosineAnnealingLR(o, c['epochs'])
            with patch.object(start.runtime.os, 'sched_getaffinity', return_value=set(range(10)), create=True):
                fresh = start.initialize(request, model_factory, optimizer, scheduler)
                self.assertEqual(fresh['plan'].tasks('new'), {'D', 'M'})
                checkpoint = root/'resume.pth'
                start.runtime.save_checkpoint(checkpoint, fresh['model'], fresh['optimizer'],
                    fresh['scheduler'], fresh['protocol'], 3, 8)
                restored = start.initialize(dict(request, resume=str(checkpoint)), model_factory, optimizer, scheduler)
                self.assertEqual((restored['epoch'], restored['step']), (3, 8))
                for k, value in source.state_dict().items():
                    torch.testing.assert_close(restored['model'].state_dict()[k], value)
                with self.assertRaises(ValueError):
                    start.initialize(dict(request, resume=str(checkpoint), purchases=[]), model_factory, optimizer, scheduler)
                with self.assertRaises(ValueError):
                    start.prepare(dict(request, annotation_files=[str(root/'missing')]))


if __name__ == '__main__':
    unittest.main()
