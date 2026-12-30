"""CPU-only checks for the numeric report merger."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np

from merge_results import merge, paired


class MergeResultsTests(unittest.TestCase):
    def test_identical_predictions(self):
        values = np.zeros((150, 2))
        result = paired(values, values, np.arange(150))
        for metric in result.values():
            self.assertEqual(metric, {'delta': 0.0, 'ci95': [0.0, 0.0]})

    def test_constant_difference(self):
        result = paired(np.ones((150, 2)), np.zeros((150, 2)), np.arange(150))
        for metric in result.values():
            self.assertEqual(metric, {'delta': 1.0, 'ci95': [1.0, 1.0]})

    def test_missing_scene_rejected(self):
        with self.assertRaises(AssertionError):
            paired(np.zeros((149, 2)), np.zeros((149, 2)), np.arange(149))

    def test_unsafe_archive_member_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root/'unsafe.tar.gz'
            with tarfile.open(archive, 'w:gz') as bundle:
                info = tarfile.TarInfo('../outside.json')
                info.size = 2
                bundle.addfile(info, io.BytesIO(b'{}'))
            with self.assertRaises(AssertionError):
                merge([archive], root/'reports')
            self.assertFalse((root/'reports').exists())


if __name__ == '__main__':
    unittest.main()
