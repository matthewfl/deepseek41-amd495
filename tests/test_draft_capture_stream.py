import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import threading
import time
import unittest

spec = importlib.util.spec_from_file_location('draft_capture_stream', Path(__file__).parents[1] / 'tools/draft_capture_stream.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
DraftCaptureStream = module.DraftCaptureStream


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('simulated capture did not progress')
        time.sleep(.001)


def claim(directory):
    wait_for(lambda: (directory / 'arm').exists())
    os.rename(directory / 'arm', directory / 'claimed')
    return json.loads((directory / 'claimed').read_text())


def complete(directory, provenance, position=0, success=True):
    metadata = dict(provenance=provenance, position=position, seed_token=7,
                    dtype='float32-native-endian', features_shape=[1, 1, 2],
                    noise_shape=[3, 2], hidden_shape=[3, 2], block_size=3,
                    forward_success=success)
    if success:
        for name, size in [('features.f32', 8), ('noise.f32', 24), ('noise_ids.i32', 12),
                           ('hidden.f32', 24), ('confidence_hidden.f32', 24)]:
            (directory / name).write_bytes(bytes([position % 256]) * size)
    (directory / 'metadata.json.tmp').write_text(json.dumps(metadata))
    os.rename(directory / 'metadata.json.tmp', directory / 'metadata.json')


class CaptureStreamTests(unittest.TestCase):
    def test_atomic_rearm_archive_and_gap(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, archive = Path(temporary) / 'capture', Path(temporary) / 'cases'
            seen, failures = [], []
            def writer():
                try:
                    for position in (0, 3, 12):
                        provenance = claim(directory)
                        self.assertEqual(provenance['request'], 'cold diagnostic')
                        seen.append(provenance[module.CASE_ID])
                        complete(directory, provenance, position)
                except BaseException as error:
                    failures.append(error)
            with DraftCaptureStream(directory, archive, provenance={'request': 'cold diagnostic'},
                                    max_captures=3, max_step_tokens=3) as stream:
                (directory / 'unrelated.txt').write_text('keep')
                thread = threading.Thread(target=writer)
                thread.start()
                thread.join(3)
                self.assertFalse(thread.is_alive())
                wait_for(lambda: stream.snapshot()['stop_reason'] == 'capture_limit')
            self.assertFalse(failures)
            result = json.loads(stream.manifest_path.read_text())
            self.assertEqual(len(set(seen)), 3)
            self.assertEqual(len(result['cases']), 3)
            self.assertEqual(result['gaps'][0]['minimum_uncaptured_rounds'], 2)
            self.assertFalse(result['errors'])
            self.assertFalse((directory / 'arm').exists())
            self.assertEqual((directory / 'unrelated.txt').read_text(), 'keep')
            for case in result['cases']:
                folder = Path(case['capture'])
                self.assertEqual({p.name for p in folder.iterdir()}, set(module.ARCHIVE_FILES))
                self.assertEqual((folder / 'features.f32').read_bytes(), bytes([case['position']]) * 8)
                self.assertEqual(json.loads((folder / 'claimed').read_text())[module.CASE_ID], case[module.CASE_ID])

    def test_stale_and_failed_metadata_are_not_archived(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, archive = Path(temporary) / 'capture', Path(temporary) / 'cases'
            directory.mkdir()
            (directory / 'metadata.json').write_text('{}')
            with self.assertRaises(ValueError):
                with DraftCaptureStream(directory, archive):
                    self.fail('stale capture must not start')
            (directory / 'metadata.json').unlink()
            with self.assertRaisesRegex(RuntimeError, 'forward failure'):
                with DraftCaptureStream(directory, archive) as stream:
                    provenance = claim(directory)
                    complete(directory, provenance, success=False)
                    wait_for(lambda: bool(stream.snapshot()['errors']))
            self.assertFalse(stream.snapshot()['cases'])
            self.assertTrue((directory / 'claimed').exists())
            self.assertTrue(stream.snapshot()['pending_on_stop'])

    def test_case_id_mismatch_preserves_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, archive = Path(temporary) / 'capture', Path(temporary) / 'cases'
            with self.assertRaisesRegex(RuntimeError, 'case ID'):
                with DraftCaptureStream(directory, archive) as stream:
                    provenance = claim(directory)
                    complete(directory, {**provenance, module.CASE_ID: 'stale'})
                    wait_for(lambda: bool(stream.snapshot()['errors']))
            self.assertTrue((directory / 'hidden.f32').exists())
            self.assertFalse(stream.snapshot()['cases'])

    def test_stop_removes_idle_arm_but_preserves_claimed_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with DraftCaptureStream(root / 'idle', root / 'idle-cases') as idle:
                self.assertTrue((idle.directory / 'arm').exists())
            self.assertFalse((idle.directory / 'arm').exists())
            with DraftCaptureStream(root / 'busy', root / 'busy-cases') as busy:
                claim(busy.directory)
                (busy.directory / 'features.f32').write_bytes(b'partial')
            self.assertEqual(busy.snapshot()['stop_reason'], 'stopped')
            self.assertFalse(busy.snapshot()['cases'])
            self.assertTrue(busy.snapshot()['pending_on_stop'])
            self.assertEqual((busy.directory / 'features.f32').read_bytes(), b'partial')

    def test_parent_exit_and_completed_capture_at_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(.05)'])
            try:
                with DraftCaptureStream(root / 'parent', root / 'parent-cases', parent_pid=parent.pid) as stream:
                    parent.wait(timeout=3)
                    wait_for(lambda: stream.snapshot()['stop_reason'] == 'parent_exited')
                self.assertFalse((stream.directory / 'arm').exists())
            finally:
                if parent.poll() is None:
                    parent.kill()
                parent.wait()
            with DraftCaptureStream(root / 'complete', root / 'complete-cases') as completed:
                provenance = claim(completed.directory)
                complete(completed.directory, provenance)
                # Exit without waiting for polling: close must consume completion.
            self.assertEqual(len(completed.snapshot()['cases']), 1)
            self.assertFalse(completed.snapshot()['errors'])


if __name__ == '__main__':
    unittest.main()
