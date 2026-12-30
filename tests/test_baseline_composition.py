import unittest
from pathlib import Path

from framework.config import read_json
from framework.datasets.nuscenes import load_manifest, training_pool
from framework.initialization import initialize_round
from framework.rounds import advance_round


ROOT = Path(__file__).resolve().parents[1]


class BaselineCompositionTests(unittest.TestCase):
    def test_three_independent_policies_share_round_state(self):
        manifest = load_manifest(ROOT / "examples/nuscenes_scene_manifest.json")
        strategies = ROOT / "configs/strategies"
        examples = ROOT / "examples"
        initial = initialize_round(manifest, read_json(strategies / "activeft.json"), 2, seed=42,
                                   artifacts=read_json(examples / "activeft/synthetic_selection.json"))
        first = advance_round(manifest, initial, read_json(strategies / "coreset.json"), 2,
                              artifacts=read_json(examples / "coreset/synthetic_embeddings.json"))
        second = advance_round(manifest, first, read_json(strategies / "vaal.json"), 1,
                               artifacts=read_json(examples / "vaal/synthetic_scores.json"))
        eligible = set(training_pool(manifest))
        labeled = set()
        for index, (state, expected) in enumerate(zip((initial, first, second),
                                                       (["01", "04"], ["05", "03"], ["06"]))):
            self.assertEqual(state["round"], index)
            self.assertEqual(state["selected_ids"], ["demo-train-" + n for n in expected])
            self.assertTrue(labeled.isdisjoint(state["selected_ids"]))
            labeled.update(state["selected_ids"])
            self.assertEqual(set(state["labeled_ids"]), labeled)
            self.assertEqual(set(state["pool_ids"]), eligible - labeled)
            self.assertEqual(state["artifact_provenance"]["source_type"], "synthetic")
