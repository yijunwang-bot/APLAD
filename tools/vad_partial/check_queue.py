"""CPU-only queue safety tests; never spawn actual training."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import two_card_queue as q


class QueueTests(unittest.TestCase):
    def run_case(self, alive=False, finished=True, busy=False):
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            os.chdir(root)
            try:
                Path('checks').mkdir()
                rows = [dict(gpu=g, before=b, pid=p, after=a, start='original',
                             status='waiting') for g,b,p,a in q.LANES]
                q.STATE.write_text(json.dumps(rows))
                with patch.object(q, 'ROOT', root), \
                     patch.object(q, '__file__', str(root/'two_card_queue.py')), \
                     patch.object(q, 'identity', return_value='original' if alive else None), \
                     patch.object(q, 'complete', side_effect=lambda g: finished and g in ('map','motion')), \
                     patch.object(q, 'group_idle', return_value=True), \
                     patch.object(q.time, 'sleep', side_effect=InterruptedError), \
                     patch.object(q.launch, 'spawn', side_effect=SystemExit if busy else None,
                                  return_value={'pid': 123}) as spawn, \
                     patch.dict(os.environ, {}, clear=False), contextlib.redirect_stdout(io.StringIO()):
                    if alive or (finished and busy):
                        with self.assertRaises(InterruptedError):
                            q.main()
                    else:
                        q.main()
                    return json.loads(q.STATE.read_text()), spawn.call_args_list
            finally:
                os.chdir(old)

    def test_live_predecessors_never_launch(self):
        rows, calls = self.run_case(alive=True)
        self.assertFalse(calls)
        self.assertTrue(all(r['status']=='waiting' for r in rows))

    def test_failed_predecessors_never_launch(self):
        rows, calls = self.run_case(finished=False)
        self.assertFalse(calls)
        self.assertTrue(all(r['status']=='predecessor_failed' for r in rows))

    def test_busy_gpu_keeps_waiting(self):
        rows, calls = self.run_case(busy=True)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(r['status']=='waiting' for r in rows))

    def test_finished_predecessors_launch_only_two_assigned_lanes(self):
        rows, calls = self.run_case()
        self.assertEqual([(c.args[1], c.args[2][2]) for c in calls], [('1','det'),('6','random')])
        self.assertTrue(all(r['status']=='launched' for r in rows))


if __name__ == '__main__':
    unittest.main()
