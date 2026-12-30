import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('decode_audit',
    Path(__file__).resolve().parents[1]/'tools/navsim/workbook_decode_audit.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Tests(unittest.TestCase):
    def camera(self):
        return SimpleNamespace(sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=np.zeros(3),
                               intrinsics=np.array([[100., 0, 20], [0, 100, 20], [0, 0, 1]]))

    def test_calibration_accepts_rigid_transform(self):
        module.calibration(self.camera())

    def test_calibration_rejects_reflection_and_nonfinite(self):
        camera = self.camera()
        camera.sensor2lidar_rotation[0, 0] = -1
        with self.assertRaises(ValueError):
            module.calibration(camera)
        camera = self.camera()
        camera.sensor2lidar_translation[0] = np.nan
        with self.assertRaises(ValueError):
            module.calibration(camera)

    def test_hidden_annotations_cannot_be_read_by_get_or_index(self):
        frame = module.Hidden(anns='fixture', timestamp=1)
        for getter in (lambda: frame['anns'], lambda: frame.get('anns')):
            with self.assertRaises(AssertionError):
                getter()
        self.assertEqual(frame['timestamp'], 1)


if __name__ == '__main__':
    unittest.main()
