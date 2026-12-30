import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('sensor_audit',
    Path(__file__).resolve().parents[1]/'tools/navsim/workbook_sensor_audit.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Guard(dict):
    def __getitem__(self, key):
        if key == 'anns':
            raise AssertionError('Unpurchased annotations read')
        return super().__getitem__(key)


class Tests(unittest.TestCase):
    def test_paths_metadata_and_hidden_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'sensor').write_bytes(b'header')
            (root/'sg-one-north').mkdir()
            (root/'sg-one-north/map.gpkg').write_bytes(b'fixture')
            row = Guard(token='t', cams={c: {'data_path': 'sensor'} for c in ('CAM_L0','CAM_F0','CAM_R0')},
                        lidar_path='sensor', map_location='sg-one-north')
            anchor = dict(start=0, window_tokens=['t'])
            errors, city = module.audit_window(anchor,[row],root,root,1)
            self.assertEqual(errors,[])
            row['lidar_path']='absent'
            self.assertTrue(module.audit_window(anchor,[row],root,root,1)[0])
            with self.assertRaises(ValueError):
                module.audit_window(dict(start=0,window_tokens=['wrong']),[row],root,root,1)

    def test_reject_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                module.within(Path(directory),'../outside')


if __name__ == '__main__':
    unittest.main()
