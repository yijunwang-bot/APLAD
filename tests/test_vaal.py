import hashlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from aplad.config import read_json
from aplad.strategies.vaal import vaal_update


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vaal_bridge", ROOT / "tools/vaal/score_scenes.py")
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class VAALTests(unittest.TestCase):
    def setUp(self):
        self.artifact = read_json(ROOT / "examples/vaal/synthetic_scores.json")
        self.strategy = read_json(ROOT / "configs/strategies/vaal.json")
        self.manifest = read_json(ROOT / "examples/nuscenes_scene_manifest.json")
        self.labeled = set(self.artifact["labeled_ids"])
        self.remaining = set(self.artifact["scores"])

    def select(self):
        return vaal_update(self.strategy, self.manifest, 2, self.labeled, self.remaining, 1, 123, self.artifact)

    def test_low_probability_and_two_level_means(self):
        selected, audit = self.select()
        self.assertEqual(selected, ["demo-train-06"])
        self.assertEqual([r["scene_token"][-2:] for r in audit["ranking"]], ["06", "07", "02"])
        self.assertAlmostEqual(audit["ranking"][0]["p_labeled"], 0.2)
        self.assertEqual(audit["ranking"][0]["num_frames"], 2)
        self.assertEqual(audit["ranking"][0]["frame_scope"], "synthetic_explicit_frames")
        views = self.artifact["views"]
        self.artifact["scores"]["demo-train-07"]["07-a"] = {v: 0.5 for v in views}
        self.assertEqual([r["scene_token"][-2:] for r in self.select()[1]["ranking"]], ["06", "02", "07"])

    def test_reject_invalid_scores_and_incomplete_coverage(self):
        row = self.artifact["scores"]["demo-train-07"]["07-a"]
        for bad in (float("nan"), float("inf"), -0.001, 1.001, True, "0.2"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "probabilities"):
                row["CAM_FRONT"] = bad
                self.select()
        del row["CAM_FRONT"]
        with self.assertRaisesRegex(ValueError, "camera view"):
            self.select()
        del self.artifact["scores"]["demo-train-07"]
        with self.assertRaisesRegex(ValueError, "remaining"):
            self.select()

    def test_model_frames_match_full_or_legacy_index(self):
        self.artifact["source_type"] = "model_inference"
        with self.assertRaisesRegex(ValueError, "prediction_frames"):
            self.select()
        for scene in self.manifest["scenes"]:
            token = scene["scene_token"]
            if token in self.remaining:
                keys = list(self.artifact["scores"][token])
                scene["prediction_frames"] = dict.fromkeys(keys, 6)
                if token.endswith("06"):
                    scene["prediction_frames"] = {keys[0]: 1}
                    scene["sample_tokens"] = keys
        audit = self.select()[1]["ranking"]
        self.assertEqual([r["frame_scope"] for r in audit],
                         ["all_manifest_sample_tokens", "legacy_prediction_frames", "legacy_prediction_frames"])
        del self.artifact["scores"]["demo-train-06"]["06-b"]
        with self.assertRaisesRegex(ValueError, "sample_tokens"):
            self.select()

    def test_mock_bridge_scores_mapped_images_and_binds_checkpoint(self):
        views = ["CAM_FRONT", "CAM_BACK"]
        manifest = {"version": "demo", "scenes": [
            dict(scene_token=s, split="train", annotation_status="available", sample_tokens=[s + "-a"])
            for s in ("old", "new")
        ]}
        previous = dict(round=0, labeled_ids=["old"], pool_ids=["new"])
        meta = dict(schema_version=1, dataset_version="demo", round=1, labeled_ids=["old"], checkpoint_id="pair",
                    latent_dim=32, views=views, preprocessing=self.artifact["preprocessing"],
                    vae_sha256="a" * 64, discriminator_sha256="b" * 64)
        images = dict(views=views, images={"new": {"new-a": {"CAM_FRONT": "front.jpg", "CAM_BACK": "back.jpg"}}})
        factory = Mock(return_value=Mock(side_effect=[[0.1], [0.7]]))
        with patch.object(Path, "is_file", return_value=True):
            output = bridge.score(manifest, previous, images, meta, ROOT, 1, factory)
            self.assertEqual(output["scores"]["new"]["new-a"], {"CAM_FRONT": 0.1, "CAM_BACK": 0.7})
            self.assertEqual(output["source_type"], "model_inference")
            self.assertIn(meta["vae_sha256"], output["checkpoint_id"])
            self.assertEqual(factory.return_value.call_args_list[0].args[0], [(ROOT / "front.jpg").resolve()])
            with self.assertRaisesRegex(ValueError, "different round"):
                bridge.score(manifest, previous, images, dict(meta, round=2), ROOT, 1, factory)
            images["images"]["new"]["new-a"]["CAM_BACK"] = "front.jpg"
            with self.assertRaisesRegex(ValueError, "reused"):
                bridge.score(manifest, previous, images, meta, ROOT, 1, factory)
        factory.assert_called_once()

    def test_state_dict_load_uses_digest_weights_only_and_strict_keys(self):
        payload = b"mock checkpoint bytes"
        digest = hashlib.sha256(payload).hexdigest()
        torch, network = Mock(), Mock()
        torch.load.return_value = {"model.weight": object()}
        torch.is_tensor.return_value = True
        with patch.object(Path, "open", side_effect=lambda *args, **kwargs: io.BytesIO(payload)):
            bridge.load_state_dict(torch, network, "weights.pt", digest)
            self.assertEqual(torch.load.call_args.kwargs, dict(map_location="cpu", weights_only=True))
            network.load_state_dict.assert_called_once_with(torch.load.return_value, strict=True)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                bridge.load_state_dict(torch, network, "weights.pt", "0" * 64)
            self.assertEqual(torch.load.call_count, 1)


if __name__ == "__main__":
    unittest.main()
