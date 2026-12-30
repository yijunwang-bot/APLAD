import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "tools/vad_partial"


class IsolationTests(unittest.TestCase):
    def test_parent_and_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "Evo-Sim"
            ops = root / "hip-ad" / "ops"
            old.mkdir()
            ops.mkdir(parents=True)
            (old / "evo_core.py").touch()
            entries = [SCRIPTS / "isolation", SCRIPTS, old, ops]
            if os.name != "nt":
                alias = root / "alias"
                alias.symlink_to(old, target_is_directory=True)
                entries.append(alias)
            env = dict(os.environ, APLAD_VAD_NODE="5", PYTHONNOUSERSITE="1",
                       PYTHONPATH=os.pathsep.join(map(str, entries)))
            result = subprocess.run([sys.executable, "-B", str(SCRIPTS / "check_isolation.py")],
                                    cwd=root, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.splitlines(), ["ISOLATION_OK child", "ISOLATION_OK parent"])
            # A different, unfiltered import location must stop the process.
            (root / "evo_core.py").touch()
            env["PYTHONPATH"] += os.pathsep + str(root)
            failed = subprocess.run([sys.executable, "-B", "-c", "print('started')"],
                                    cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("evo_core is still importable", failed.stderr)
            self.assertNotIn("started", failed.stdout)
