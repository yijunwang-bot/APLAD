import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('inventory',
    Path(__file__).resolve().parents[1]/'tools/navsim/workbook_pool_inventory.py')
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class Hidden(dict):
    def __getitem__(self, key):
        if key == 'anns':
            raise AssertionError('Ground truth accessed')
        return super().__getitem__(key)


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows = [Hidden(token=str(i), timestamp=i*500000, roadblock_ids=['r']) for i in range(20)]
        self.spec = dict(num_history_frames=2, num_future_frames=3, frame_interval=1,
                         has_route=True, tokens=['2','3','7','10'], max_scenes=None)

    def test_tokens_applied_before_spacing(self):
        rows, rejected = inventory.windows(self.rows,self.spec)
        self.assertEqual([r['anchor_token'] for r in rows],['2','3','7','10'])
        self.assertEqual(rejected,[])
        sparse, _ = inventory.windows(self.rows,self.spec,True)
        self.assertEqual([r['anchor_token'] for r in sparse],['2','7'])

    def test_route_and_bad_time_explicit(self):
        self.rows[2]['roadblock_ids']=[]
        rows,_ = inventory.windows(self.rows,self.spec)
        self.assertNotIn('2',[r['anchor_token'] for r in rows])
        self.rows[7]['timestamp']+=250000
        rows,rejected=inventory.windows(self.rows,self.spec)
        self.assertIn('7',rejected)

    def test_missing_whitelist_and_official_stride(self):
        config=dict(self.spec,tokens=None,frame_interval=2)
        rows,_=inventory.windows(self.rows,config)
        self.assertEqual([r['start'] for r in rows],list(range(0,16,2)))
        with self.assertRaises(ValueError):
            inventory.windows(self.rows,dict(config,max_scenes=1))


if __name__=='__main__':
    unittest.main()
