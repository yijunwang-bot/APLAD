"""Validate source locks without importing or executing upstream model code."""
import configparser
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SourceConfigurationTests(unittest.TestCase):
    def test_submodules_match_source_locks(self):
        locks = json.loads((ROOT / "integrations/sources.json").read_text(encoding="utf-8"))
        modules = configparser.ConfigParser()
        modules.read(str(ROOT / ".gitmodules"), encoding="utf-8")
        self.assertEqual(set(modules.sections()), {
            'submodule "' + lock["local_directory"] + '"'
            for name, lock in locks.items() if name != "schema_version"
        })
        for name in sorted(set(locks) - {"schema_version"}):
            lock = locks[name]
            section = 'submodule "' + lock["local_directory"] + '"'
            with self.subTest(model=name):
                self.assertEqual(modules[section]["path"], lock["local_directory"])
                # Git clone URLs may append .git to the same canonical URL.
                url = modules[section]["url"]
                if url.endswith(".git"):
                    url = url[:-4]
                self.assertEqual(url, lock["repository"])
                self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", lock["commit"]))

    def test_solver_artifact_versions_match_the_official_sources(self):
        locks = json.loads((ROOT / "integrations/sources.json").read_text(encoding="utf-8"))
        for strategy, source in (("activeft", "activeft"), ("coreset_gurobi", "coreset")):
            config = ROOT / "configs/strategies" / (strategy + ".json")
            self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["upstream_commit"],
                             locks[source]["commit"])

    def test_vad_config_matches_pinned_source(self):
        model = json.loads((ROOT / "configs/models/vad.json").read_text(encoding="utf-8"))
        locks = json.loads((ROOT / model["source_lock"]).read_text(encoding="utf-8"))
        self.assertEqual(model["repo_commit"], locks["vad"]["commit"])
        self.assertEqual(model["integration_status"], "source_only")
        self.assertTrue(model["native_config"].startswith("projects/configs/VAD/"))


if __name__ == "__main__":
    unittest.main()
