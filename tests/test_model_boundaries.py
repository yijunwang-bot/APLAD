import unittest
from framework.models import MODELS


class ModelBoundaryTests(unittest.TestCase):
    def test_transfuser_registered_as_source_only(self):
        model = MODELS["transfuser"]()
        self.assertEqual(model.requirements()["status"], "source_only")
        self.assertEqual(model.requirements()["dataset_family"], "carla")

    def test_vad_registered_as_source_only(self):
        model = MODELS["vad"]()
        self.assertEqual(model.requirements()["status"], "source_only")
        self.assertEqual(model.requirements()["dataset_family"], "nuscenes")

    def test_model_execution_explicitly_unavailable(self):
        for name, adapter in MODELS.items():
            with self.subTest(model=name):
                with self.assertRaises(NotImplementedError):
                    adapter().train({})


if __name__ == "__main__":
    unittest.main()
