import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from framework.datasets.navsim_admission import ROLES, admit, verify_inputs


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.paths = [Path(folder.name) / name for name in ("inventory", "sensor", "decode")]
        self.policy = dict(seed=42, roles={r: dict(logs=[r], count=1) for r in ROLES})
        self.logs = [dict(log_name=r, anchors=[
            dict(anchor_token=r+str(i), window_tokens=[r+str(i), r+str(i+1)])
            for i in range(2)]) for r in ROLES]

    def run_plan(self, stale=False):
        inventory = dict(logs=self.logs, anchor_count=12, official_history=1, official_future=1,
                         official_stride=1, inventory_stride=1, non_overlap=False,
                         official_token_filter_applied=True)
        raw = json.dumps(inventory).encode()
        self.paths[0].write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        rows = [dict(a, log_name=l["log_name"], passed=True) for l in self.logs for a in l["anchors"]]
        sensor = dict(source_inventory_sha=digest, passed=rows, failed=[], failed_count=0, passed_count=12)
        decode = dict(inventory_sha="" if stale else digest, results=rows, full_inventory_covered=True,
                      passed_count=12, failed_count=0)
        for path, data in zip(self.paths[1:], (sensor, decode)):
            path.write_text(json.dumps(data))
        return admit(*self.paths, self.policy)

    def test_repeatable_and_exact(self):
        plan = self.run_plan()
        self.assertEqual(plan, self.run_plan())
        self.assertEqual(plan["planning_count"], 2)
        self.assertEqual(plan["unique_frames"], 12)
        rows = [a for group in plan["roles"].values() for a in group]
        verify_inputs(rows, reversed(rows))
        for invalid in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                verify_inputs(rows, invalid)

    def test_reject_stale_audit(self):
        with self.assertRaisesRegex(ValueError, "audits"):
            self.run_plan(stale=True)

    def test_reject_excess_and_shared_logs(self):
        spec = self.policy["roles"]["candidate"]
        spec["count"] = 3
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.run_plan()
        spec.update(count=1, logs=["validation"])
        with self.assertRaisesRegex(ValueError, "shared log"):
            self.run_plan()

    def test_reject_cross_log_future_overlap(self):
        self.logs[0]["anchors"][1]["window_tokens"][1] = "validation0"
        with self.assertRaisesRegex(ValueError, "Frame shared"):
            self.run_plan()
