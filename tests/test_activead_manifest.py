import importlib.util
import io
import pickle
import unittest
from pathlib import Path


EXPORTER = Path(__file__).resolve().parents[1] / "tools/nuscenes/export_activead_manifest.py"
SPEC = importlib.util.spec_from_file_location("export_activead_manifest", EXPORTER)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


class ActiveADManifestTests(unittest.TestCase):
    def setUp(self):
        self.scenes = [
            dict(token="a", name="train", description="Night, rainy", nbr_samples=3,
                 first_sample_token="0", last_sample_token="2"),
            dict(token="b", name="val", description="Day", nbr_samples=3,
                 first_sample_token="3", last_sample_token="5"),
        ]
        frames = [
            dict(token="0", prev="", next="1", scene_token="a", timestamp=1000000,
                 ego2global_translation=[0, 0, 0], gt_ego_fut_cmd=[0, 1, 0], gt_ego_fut_masks=[1, 1]),
            dict(token="1", prev="0", next="2", scene_token="a", timestamp=2000000,
                 ego2global_translation=[3, 4, 0], gt_ego_fut_cmd=[1, 0, 0], gt_ego_fut_masks=[1, 0]),
            dict(token="2", prev="1", next="", scene_token="a", timestamp=4000000,
                 ego2global_translation=[3, 2, 3], gt_ego_fut_cmd=[0, 1, 0], gt_ego_fut_masks=[0, 0]),
        ]
        self.vad = dict(metadata=dict(version="v1.0-trainval"), infos=list(reversed(frames)))

    def manifest(self):
        return exporter.build_manifest(self.scenes, self.vad, ["train"])

    def test_scene_summary_uses_actual_elapsed_time(self):
        result = self.manifest()
        self.assertEqual(result["metadata"]["num_frames"], 3)
        self.assertEqual(result["metadata"]["num_prediction_frames"], 2)
        self.assertEqual(len(result["scenes"]), 1)
        scene = result["scenes"][0]
        self.assertEqual((scene["split"], scene["annotation_status"]), ("train", "available"))
        self.assertEqual(scene["num_frames"], 3)
        self.assertEqual(scene["sample_tokens"], ["0", "1", "2"])
        self.assertEqual(scene["prediction_frames"], {"0": 2, "1": 1})
        self.assertEqual(scene["activead"]["left_count"], 2)
        self.assertEqual(scene["activead"]["right_count"], 1)
        self.assertEqual(scene["activead"]["environment"], "NR")
        self.assertAlmostEqual(scene["activead"]["mean_speed_mps"], 7 / 3)

    def test_environment_proxy_recognizes_keywords(self):
        for description, expected in [("train passing", "DS"), ("Rain", "DR"),
                                      ("night-time", "NS"), ("Night, raining", "NR")]:
            with self.subTest(description=description):
                self.scenes[0]["description"] = description
                self.assertEqual(self.manifest()["scenes"][0]["activead"]["environment"], expected)

    def test_official_split_requires_all_and_only_train_scenes(self):
        with self.assertRaisesRegex(ValueError, "official train"):
            exporter.build_manifest(self.scenes, self.vad, ["train", "missing"])
        self.vad["infos"][0]["scene_token"] = "b"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.manifest()

    def test_reject_invalid_keyframe_chain(self):
        frame = self.vad["infos"][0]
        for key, value, message in [
            ("token", "0", "duplicate"),
            ("prev", "unknown", "Broken sample chain"),
            ("timestamp", 2000000, "endpoints|timestamp"),
            ("ego2global_translation", [float("nan"), 0], "position"),
            ("gt_ego_fut_cmd", [1, 1, 0], "driving command"),
        ]:
            with self.subTest(key=key):
                original = frame[key]
                frame[key] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.manifest()
                frame[key] = original
        self.vad["infos"].pop()
        with self.assertRaisesRegex(ValueError, "sample count"):
            self.manifest()

    def test_pickle_reader_allows_data_and_rejects_unlisted_globals(self):
        data = self.vad
        self.assertEqual(exporter.VadInfoUnpickler(io.BytesIO(pickle.dumps(data))).load(), data)
        blob = pickle.dumps(complex(1, 2))
        with self.assertRaisesRegex(pickle.UnpicklingError, "Unsupported"):
            exporter.VadInfoUnpickler(io.BytesIO(blob)).load()

    def test_invalid_future_masks_are_rejected(self):
        for mask in ([], [1, 0, 1], [2, 0], [1, float("nan")], [[1], [0]], None):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "mask"):
                self.vad["infos"][0]["gt_ego_fut_masks"] = mask
                self.manifest()


if __name__ == "__main__":
    unittest.main()
