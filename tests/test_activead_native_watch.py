import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


class WatchParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # fcntl is Linux-only; tests exercise the standalone JSON parser locally.
        import sys
        import types
        from unittest.mock import patch
        default_source = Path(__file__).resolve().parents[1]/'tools/vad_partial/watch_activead_native.py'
        source = Path(os.environ.get('NATIVE_WATCH_TEST_SOURCE', str(default_source)))
        spec = importlib.util.spec_from_file_location('native_watch', source)
        cls.module = importlib.util.module_from_spec(spec)
        storage_spec = importlib.util.spec_from_file_location('native_storage', source.with_name('native_storage.py'))
        cls.storage = importlib.util.module_from_spec(storage_spec)
        storage_spec.loader.exec_module(cls.storage)
        with patch.object(sys, 'path', [str(source.parent)] + sys.path), \
                patch.dict(sys.modules, {'fcntl': types.ModuleType('fcntl'), 'native_storage': cls.storage}):
            spec.loader.exec_module(cls.module)

    def parse(self, content):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'log.json'
            path.write_text(content)
            return self.module.progress(path)

    def test_ignores_environment_and_unfinished_last_record(self):
        row = dict(mode='train', epoch=1, iter=100, loss=26.5, grad_norm=19.0)
        actual = self.parse(json.dumps({'environment': 'fixture'})+'\n'+json.dumps(row)+'\n{"mode":')
        self.assertEqual(actual, row)

    def test_rejects_nonfinite_metrics(self):
        with self.assertRaises(AssertionError):
            self.parse(json.dumps(dict(mode='train', loss=float('nan'), grad_norm=1))+'\n')

    def test_preserves_latest_epoch_record(self):
        rows = [dict(mode='train', epoch=e, iter=100, loss=1, grad_norm=2) for e in (1, 2)]
        self.assertEqual(self.parse(''.join(json.dumps(r)+'\n' for r in rows)), rows[-1])

    def test_native_final_log_is_only_a_checkpoint_candidate(self):
        done = self.module.completion_candidate
        self.assertFalse(done(dict(epoch=19, iter=704), 704, ''))
        self.assertFalse(done(dict(epoch=20, iter=600), 704, ''))
        self.assertTrue(done(dict(epoch=20, iter=700), 704, ''))
        self.assertTrue(done(dict(epoch=20, iter=704), 704, ''))

    def test_errors_prevent_automatic_evaluation(self):
        row = dict(epoch=20, iter=704)
        self.assertFalse(self.module.completion_candidate(row, 704, 'ChildFailedError'))
        self.assertFalse(self.module.completion_candidate(row, 704, 'Traceback (most recent call last)'))

    def watch_fixture(self, directory, final, checkpoint=False):
        root = Path(directory)/'attempt'
        (root/'train').mkdir(parents=True)
        console = root/'console.log'
        console.write_text('fixture, not a real training result\n')
        (root/'launch_03.json').write_text(json.dumps(dict(pid=99999999, log=str(console))))
        (root/'sampler_source_audit.json').write_text(json.dumps(dict(per_rank_steps=[704]*4)))
        row = dict(mode='train', epoch=final[0], iter=final[1], loss=1, grad_norm=2)
        (root/'train/20261229_093115.log.json').write_text(json.dumps(row)+'\n')
        if checkpoint:
            (root/'train/epoch_20.pth').touch()
        return root

    def test_incomplete_training_never_starts_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.watch_fixture(directory, (1, 100))
            with patch.object(self.module, 'ROOT', root), \
                 patch.object(self.module, 'identity', return_value=None), \
                 patch.object(self.module.os, 'sched_getaffinity', return_value=set(range(10)), create=True), \
                 patch.object(self.module.subprocess, 'Popen') as spawn:
                self.module.watch()
            spawn.assert_not_called()
            self.assertEqual(json.loads((root/'completion_watch.json').read_text())['status'],
                             'training_terminal_without_clean_epoch20_no_restart')

    def test_no_idle_gpu_exits_without_reservation(self):
        import sys
        import types
        gpu = types.ModuleType('gpu_check')
        gpu.available = Mock(return_value=None)
        with tempfile.TemporaryDirectory() as directory:
            root = self.watch_fixture(directory, (20, 700), checkpoint=True)
            child = Mock(pid=12345)

            def finish_checkpoint():
                (root/'checkpoint_check_20.json').write_text('{}')
                return 0

            child.wait.side_effect = finish_checkpoint
            with patch.object(self.module, 'ROOT', root), \
                 patch.object(self.module, 'identity', return_value=None), \
                 patch.object(self.module.os, 'sched_getaffinity', return_value=set(range(10)), create=True), \
                 patch.dict(sys.modules, {'gpu_check': gpu}), \
                 patch.object(self.module, 'archive_completed'), \
                 patch.object(self.module, 'evaluation_storage'), \
                 patch.object(self.module.subprocess, 'Popen', return_value=child) as spawn:
                self.module.watch()
            spawn.assert_called_once()
            self.assertEqual(Path(spawn.call_args.args[0][2]), self.module.SCRIPTS / 'native_checkpoint.py')
            self.assertEqual(spawn.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual([c.args[0] for c in gpu.available.call_args_list], ['2', '3', '4', '5'])
            self.assertEqual(json.loads((root/'completion_watch.json').read_text())['status'],
                             'awaiting_idle_gpu_exited_without_reservation')

    def test_complete_run_uses_only_idle_card_then_cpu_score(self):
        import sys
        import types
        gpu = types.ModuleType('gpu_check')
        gpu.query = Mock(return_value=[['0000:01:00.0', 'GPU-fixture']])
        with tempfile.TemporaryDirectory() as directory:
            root = self.watch_fixture(directory, (20, 700), checkpoint=True)
            stages = []

            def available(index, evaluation):
                self.assertEqual(stages, ['checkpoint'])
                return None if index == '2' else 'GPU-fixture'

            gpu.available = Mock(side_effect=available)

            def spawn(args, env, **kwargs):
                action = 'checkpoint' if Path(args[2]).name == 'native_checkpoint.py' else args[-1]
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0' if action == 'infer' else '')
                self.assertEqual(env['EXPECTED_GPU_UUID'], 'GPU-fixture' if action == 'infer' else '')
                stages.append(action)
                child = Mock(pid=12345)

                def finish():
                    if action == 'checkpoint':
                        (root/'checkpoint_check_20.json').write_text('{}')
                        return 0
                    out = root/'eval_epoch20'
                    out.mkdir(exist_ok=True)
                    (out/('inference.json' if action == 'infer' else 'summary.json')).write_text('{}')
                    return 0

                child.wait.side_effect = finish
                return child

            with patch.object(self.module, 'ROOT', root), \
                 patch.object(self.module, 'identity', return_value=None), \
                 patch.object(self.module.os, 'sched_getaffinity', return_value=set(range(10)), create=True), \
                 patch.dict(sys.modules, {'gpu_check': gpu}), \
                 patch.object(self.module, 'archive_completed'), \
                 patch.object(self.module, 'evaluation_storage'), \
                 patch.object(self.module.subprocess, 'Popen', side_effect=spawn):
                self.module.watch()
            self.assertEqual(stages, ['checkpoint', 'infer', 'score'])
            self.assertEqual([c.args[0] for c in gpu.available.call_args_list], ['2', '3'])
            self.assertEqual(json.loads((root/'completion_watch.json').read_text())['status'],
                             'epoch20_evaluation_complete')

    def test_bad_checkpoint_never_requests_a_gpu(self):
        import sys
        import types
        gpu = types.ModuleType('gpu_check')
        gpu.available = Mock()
        with tempfile.TemporaryDirectory() as directory:
            root = self.watch_fixture(directory, (20, 700), checkpoint=True)
            child = Mock(pid=12345)
            child.wait.return_value = 1
            with patch.object(self.module, 'ROOT', root), \
                 patch.object(self.module, 'identity', return_value=None), \
                 patch.object(self.module.os, 'sched_getaffinity', return_value=set(range(10)), create=True), \
                 patch.dict(sys.modules, {'gpu_check': gpu}), \
                 patch.object(self.module.subprocess, 'Popen', return_value=child):
                with self.assertRaises(RuntimeError):
                    self.module.watch()
            gpu.available.assert_not_called()
            self.assertEqual(json.loads((root/'completion_watch.json').read_text())['status'], 'failed_checkpoint')

    @unittest.skipIf(os.name == 'nt', 'Real symlink lifecycle runs on Linux server')
    def test_archives_only_completed_checkpoints_and_preserves_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root, destination = Path(directory)/'attempt', Path(directory)/'storage'
            (root/'train').mkdir(parents=True)
            for epoch in (1, 2):
                (root/'train'/('epoch_%d.pth' % epoch)).write_bytes(b'fixture-checkpoint-'+str(epoch).encode())
            self.storage.archive_completed(root, destination, 1)
            self.assertTrue((root/'train/epoch_1.pth').is_symlink())
            self.assertFalse((root/'train/epoch_2.pth').is_symlink())
            self.assertEqual((root/'train/epoch_1.pth').read_bytes(), b'fixture-checkpoint-1')
            self.assertEqual((destination/'checkpoints/epoch_1.pth').read_bytes(), b'fixture-checkpoint-1')
            self.storage.archive_completed(root, destination, 1)
            self.storage.evaluation_storage(root, destination)
            self.storage.evaluation_storage(root, destination)
            self.assertTrue((root/'eval_epoch20').is_symlink())

    @unittest.skipIf(os.name == 'nt', 'Real symlink lifecycle runs on Linux server')
    def test_archive_never_overwrites_a_different_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root, destination = Path(directory)/'attempt', Path(directory)/'storage'
            (root/'train').mkdir(parents=True)
            (destination/'checkpoints').mkdir(parents=True)
            source = root/'train/epoch_1.pth'
            target = destination/'checkpoints/epoch_1.pth'
            source.write_bytes(b'new-fixture')
            target.write_bytes(b'existing-fixture')
            with self.assertRaises(AssertionError):
                self.storage.archive_completed(root, destination, 1)
            self.assertEqual(source.read_bytes(), b'new-fixture')
            self.assertEqual(target.read_bytes(), b'existing-fixture')


if __name__ == '__main__':
    unittest.main()
