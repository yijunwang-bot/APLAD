import importlib.util
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location('read_ahead',
    Path(__file__).resolve().parents[1]/'tools/vad_partial/read_ahead_native_images.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Tests(unittest.TestCase):
    def test_only_unique_camera_paths_are_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory)/'camera.jpg')
            rows = [dict(cams={'a': dict(data_path=path)}, gt_boxes='not read')]*2
            self.assertEqual(module.paths_for(rows, directory), [Path(path)])

    def test_escape_or_non_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in (str(Path(directory)/'../other.jpg'), str(Path(directory)/'label.pkl')):
                with self.assertRaises(ValueError):
                    module.paths_for([dict(cams={'a': dict(data_path=path)})], directory)


if __name__ == '__main__':
    unittest.main()
