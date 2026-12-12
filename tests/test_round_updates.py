import copy
import unittest
from unittest.mock import patch

from aplad.rounds import UPDATE_STRATEGIES, advance_round
from aplad.strategies.random_sampling import RandomSampling


class RoundUpdateTests(unittest.TestCase):
    def setUp(self):
        self.eligible = ["a", "b", "c", "d", "e"]
        self.manifest = {
            "version": "test-v1",
            "scenes": [dict(scene_token=s, split="train", annotation_status="available")
                       for s in self.eligible] + [
                dict(scene_token="val", split="val", annotation_status="available"),
                dict(scene_token="test", split="test", annotation_status="available"),
                dict(scene_token="hidden", split="train", annotation_status="unavailable"),
            ],
        }
        selected = RandomSampling().select(self.eligible, [], 1, 12)
        self.initial = dict(round=0, labeled_ids=selected, pool_ids=sorted(set(self.eligible) - set(selected)))
        self.random = {"name": "random"}
        self.active = {"name": "activead_incremental"}

    def artifacts(self, state):
        predictions = {
            scene: [dict(ego_prediction=[[0, 0]], ego_recorded=[[error, 0]], agents=[])]
            for error, scene in enumerate(sorted(state["pool_ids"]))
        }
        return dict(schema_version=1, dataset_version=self.manifest["version"], round=state["round"] + 1,
                    labeled_ids=list(state["labeled_ids"]), checkpoint_id="toy-v1",
                    source_type="synthetic", predictions=predictions)

    def test_random_initialization_then_activead_then_random(self):
        original = copy.deepcopy(self.initial)
        artifacts = self.artifacts(self.initial)
        first = advance_round(self.manifest, self.initial, self.active, 1, artifacts)
        self.assertEqual(first["selected_ids"], [self.initial["pool_ids"][-1]])
        self.assertEqual([row["scene_token"] for row in first["ranking"]], self.initial["pool_ids"][::-1])
        self.assertEqual(first["artifact_provenance"]["checkpoint_id"], "toy-v1")
        self.assertEqual(first["artifact_provenance"]["source_type"], "synthetic")
        self.assertEqual(first["dataset_version"], self.manifest["version"])
        self.assertEqual(self.initial, original)
        # The updater must rely only on cumulative labels and remaining candidates.
        first["selected_ids"] = ["test"]
        second = advance_round(self.manifest, first, self.random, 1, seed=8)
        self.assertEqual(second["round"], 2)
        self.assertEqual(second["seed"], 10)
        self.assertEqual(second["selected_ids"], RandomSampling().select(first["pool_ids"], [], 1, 10))
        self.assertFalse(set(second["selected_ids"]) & set(first["labeled_ids"]))
        self.assertEqual(sorted(second["labeled_ids"] + second["pool_ids"]), self.eligible)

    def test_random_update_then_activead_requires_new_artifacts(self):
        first = advance_round(self.manifest, self.initial, self.random, 1, seed=5)
        with self.assertRaisesRegex(ValueError, "different round"):
            advance_round(self.manifest, first, self.active, 1, self.artifacts(self.initial))
        second = advance_round(self.manifest, first, self.active, 2, self.artifacts(first))
        self.assertTrue(set(second["selected_ids"]).issubset(first["pool_ids"]))
        self.assertEqual(len(second["selected_ids"]), 2)
        self.assertEqual(len(second["labeled_ids"]), 4)

    def test_invalid_state_and_budget_fail(self):
        labeled, pool = self.initial["labeled_ids"], self.initial["pool_ids"]
        for key, value in [("round", True), ("round", -1), ("labeled_ids", labeled * 2),
                           ("dataset_version", "old"),
                           ("pool_ids", pool * 2), ("pool_ids", pool + labeled),
                           ("pool_ids", pool[1:]), ("pool_ids", pool + ["val"])]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                advance_round(self.manifest, dict(self.initial, **{key: value}), self.random, 1)
        for budget, seed in [(-1, 0), (True, 0), (len(pool) + 1, 0), (1, 3.1)]:
            with self.subTest(budget=budget, seed=seed), self.assertRaises(ValueError):
                advance_round(self.manifest, self.initial, self.random, budget, seed=seed)
        with self.assertRaises(ValueError):
            advance_round(self.manifest, self.initial, self.random, 1, self.artifacts(self.initial))

    def test_activead_artifact_schema_and_pool_checks(self):
        template = self.artifacts(self.initial)
        predictions = template["predictions"]
        for key, value in [("schema_version", True), ("dataset_version", "v2"),
                           ("round", True), ("round", 0), ("labeled_ids", []),
                           ("labeled_ids", template["labeled_ids"] * 2), ("checkpoint_id", " "),
                           ("source_type", "unknown"), ("new_key", None), ("predictions", {}),
                           ("predictions", dict(predictions, val=[]))]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                advance_round(self.manifest, self.initial, self.active, 1, dict(template, **{key: value}))
        for key in template:
            partial = template.copy()
            del partial[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                advance_round(self.manifest, self.initial, self.active, 1, partial)

    def test_exhausted_pool_can_record_zero_budget_update(self):
        full = dict(round=2, labeled_ids=self.eligible, pool_ids=[])
        state = advance_round(self.manifest, full, self.active, 0, self.artifacts(full))
        self.assertEqual(state["ranking"], [])
        self.assertEqual(state["selected_ids"], [])
        self.assertEqual(state["labeled_ids"], self.eligible)
        with self.assertRaisesRegex(ValueError, "confidence_threshold"):
            advance_round(self.manifest, full, dict(self.active, confidence_threshold=-1), 0,
                          self.artifacts(full))

    def test_update_strategy_must_return_a_valid_selection(self):
        first, second = self.initial["pool_ids"][:2]
        for invalid in ([first], [first, first], [second, "val"]):
            with self.subTest(invalid=invalid), patch.dict(
                UPDATE_STRATEGIES, {"custom": lambda *args: (invalid, {})}
            ), self.assertRaises(ValueError):
                advance_round(self.manifest, self.initial, {"name": "custom"}, 2)

    def test_unknown_options_fail_for_each_builtin_strategy(self):
        for strategy, artifacts in [(self.random, None), (self.active, self.artifacts(self.initial))]:
            with self.subTest(strategy=strategy), self.assertRaisesRegex(ValueError, "Unknown.*strategy options"):
                advance_round(self.manifest, self.initial, dict(strategy, conf_thresh=0.2), 1, artifacts)

    def test_model_predictions_require_exact_frame_tokens_and_horizons(self):
        data = self.artifacts(self.initial)
        data["source_type"] = "model_inference"
        with self.assertRaisesRegex(ValueError, "prediction_frames"):
            advance_round(self.manifest, self.initial, self.active, 1, data)
        for scene in self.manifest["scenes"]:
            token = scene["scene_token"]
            if token in data["predictions"]:
                frame = data["predictions"][token][0]
                frame["sample_token"] = token + "-first"
                scene["prediction_frames"] = {frame["sample_token"]: 1, token + "-second": 2}
                data["predictions"][token].append(
                    dict(sample_token=token + "-second", ego_prediction=[[0, 0], [0, 0]],
                         ego_recorded=[[1, 0], [2, 0]], agents=[])
                )
        snapshot = copy.deepcopy(data)
        result = advance_round(self.manifest, self.initial, self.active, 1, data)
        self.assertEqual(result["artifact_provenance"]["source_type"], "model_inference")
        self.assertEqual(snapshot, data)
        token = self.initial["pool_ids"][0]
        first, second = data["predictions"][token]
        for frames, message in [
            ([first], "Incomplete"),
            ([first, first], "duplicate"),
            ([first, dict(second, sample_token="unexpected")], "sample_token"),
            ([first, {k: v for k, v in second.items() if k != "sample_token"}], "sample_token"),
            ([first, dict(second, ego_prediction=[[0, 0]])], "length"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                data["predictions"][token] = frames
                advance_round(self.manifest, self.initial, self.active, 1, data)


if __name__ == "__main__":
    unittest.main()
