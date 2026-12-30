import contextlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from summarize_constraints import KEYS, MODES, summarize


def fixture():
    protocol = dict(groups=['m0', 'full', 'plan'], samples=['token%d' % i for i in range(8)])
    complete = dict(protocol=protocol, checkpoints={g: g+'sha' for g in protocol['groups']})
    gradients = {'protocol.json': protocol, 'complete.json': complete}
    raw = {'complete.json': complete}
    for group in protocol['groups']:
        for token in protocol['samples']:
            name = group+'_'+token+'.json'
            gradients[name] = dict(checkpoint_sha=group+'sha', parameter_buffer_sha_before='state',
                                   losses={key: 0. for key in KEYS})
            raw[name] = dict(token=token, checkpoint_sha=group+'sha',
                parameter_buffer_sha_before='state', parameter_buffer_sha_after='state',
                native_matches_gradient_run=True,
                interventions={mode: {key: dict(value=float(mode == 'no_confidence_gate'),
                    ego_output_gradient_norm=float(mode == 'no_confidence_gate')) for key in KEYS} for mode in MODES},
                counts=dict(total_queries=10, after_confidence=0, after_confidence_and_class=0,
                    agent_time_pairs_within3m_without_any_gate=3,
                    agent_time_pairs_within3m_without_confidence=2,
                    agent_time_pairs_within3m_after_gates=0,
                    valid_future_mask=[1]*6, boundary=dict(above05=0), divider=dict(above05=0),
                    direction_static_gate=False))
    return raw, gradients


def run(raw, gradients):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root/'probes.tar.gz'
        with tarfile.open(path, 'w:gz') as tar:
            for name, data in raw.items():
                payload = json.dumps(data).encode()
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        (root/'gradients.json').write_text(json.dumps(gradients))
        with contextlib.redirect_stdout(io.StringIO()):
            summarize(path, root/'gradients.json', root/'output')
        return json.loads((root/'output/constraint_summary.json').read_text())


class ConstraintSummaryTests(unittest.TestCase):
    def test_restore_counts(self):
        result = run(*fixture())
        self.assertEqual(result['groups']['plan']['modes']['no_confidence_gate']['loss_plan_col']['restored_from_native_zero'], 8)

    def test_reject_parameter_change(self):
        raw, gradients = fixture()
        raw['plan_token0.json']['parameter_buffer_sha_after'] = 'changed'
        with self.assertRaises(AssertionError):
            run(raw, gradients)

    def test_reject_native_mismatch(self):
        raw, gradients = fixture()
        raw['plan_token0.json']['interventions']['native']['loss_plan_col']['value'] = 1
        with self.assertRaises(AssertionError):
            run(raw, gradients)

    def test_reject_mask_and_nonfinite(self):
        for invalid in ('mask', 'nan'):
            raw, gradients = fixture()
            row = raw['plan_token0.json']
            if invalid == 'mask':
                row['counts']['valid_future_mask'][0] = 0
            else:
                row['interventions']['no_confidence_gate']['loss_plan_col']['value'] = float('nan')
            with self.assertRaises(AssertionError):
                run(raw, gradients)


if __name__ == '__main__':
    unittest.main()
