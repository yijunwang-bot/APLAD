import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from framework.config import read_json
from framework.datasets.nuscenes import load_manifest, training_pool
from baselines.activeft import activeft_initial


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("aplad_activeft_bridge", ROOT / "tools/activeft/select_scenes.py")
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class ActiveFTTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest(ROOT / "examples/nuscenes_scene_manifest.json")
        tokens = training_pool(self.manifest)
        self.scenes = [{"scene_token": token} for token in reversed(tokens)]
        self.strategy = read_json(ROOT / "configs/strategies/activeft.json")
        self.artifact = read_json(ROOT / "examples/activeft/synthetic_selection.json")
        self.features = dict(schema_version=1, dataset_version=self.manifest["version"], feature_id="unit-test",
                             scene_features={token: [i + 1, 1] for i, token in reversed(list(enumerate(tokens)))})

    def test_synthetic_rows_map_to_exact_scene_tokens(self):
        selected, details = activeft_initial(self.scenes, 2, self.strategy, 42, self.artifact)
        self.assertEqual(selected, ["demo-train-01", "demo-train-04"])
        self.assertEqual(details["artifact_provenance"]["source_type"], "synthetic")

    def test_bridge_passes_the_same_rows_that_it_records(self):
        with patch.object(bridge, "official_select", return_value=[0, 3]) as optimizer:
            result = bridge.select(self.manifest, self.features, 2, 42)
        optimizer.assert_called_once_with([[i + 1, 1] for i in range(7)], 2, 42)
        self.assertEqual(result["row_scene_tokens"], training_pool(self.manifest))
        self.assertEqual(result["feature_sha256"], self.artifact["feature_sha256"])
        self.assertEqual(result["upstream_commit"], self.strategy["upstream_commit"])

    def test_reject_wrong_rows_budget_seed_revision_and_invalid_indices(self):
        rows = self.artifact["row_scene_tokens"]
        for key, value in [
            ("row_scene_tokens", rows[::-1]), ("row_scene_tokens", rows[:-1] + ["val"]),
            ("selected_indices", [0, 0]), ("selected_indices", [True, 1]),
            ("selected_indices", [0, -1]), ("selected_indices", [0, 7]),
            ("selected_indices", [0]), ("budget", 3), ("seed", 0), ("upstream_commit", "a" * 40),
        ]:
            artifact = dict(self.artifact, **{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                activeft_initial(self.scenes, 2, self.strategy, 42, artifact)
        with self.assertRaises(ValueError):
            activeft_initial(self.scenes, 2, self.strategy, 42, None)

    def test_bad_features_rejected_before_optional_runtime(self):
        for key, value in [("dataset_version", "other"), ("scene_features", {}),
                           ("feature_id", ""), ("schema_version", True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                bridge.select(self.manifest, dict(self.features, **{key: value}), 2, 42)
        for bad in [[0, 0], [True, 1], [1], [float("inf"), 1]]:
            features = copy.deepcopy(self.features)
            features["scene_features"]["demo-train-04"] = bad
            with self.subTest(vector=bad), self.assertRaises(ValueError):
                bridge.select(self.manifest, features, 2, 42)
