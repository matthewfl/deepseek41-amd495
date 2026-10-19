"""The budget survives native blocking; cancellation cannot leave a killer behind."""

import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class DeadlineTests(unittest.TestCase):
    def child(self, code):
        return subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=5
        )

    def test_native_blocked_process_is_terminated(self):
        with tempfile.TemporaryDirectory() as root:
            event = Path(root) / "deadline.json"
            started = time.monotonic()
            result = self.child(
                f"""import ctypes
from ds41_deadline import InferenceDeadline
watchdog=InferenceDeadline(.2,grace=.1,event_path={str(event)!r})
watchdog.arm()
ctypes.CDLL(None).sleep(5)
"""
            )
            self.assertEqual(result.returncode, -signal.SIGTERM, result.stderr)
            self.assertLess(time.monotonic() - started, 3)
            self.assertEqual(
                json.loads(event.read_text())["status"], "hard_inference_deadline"
            )

    def test_cancelled_timer_does_not_kill_parent(self):
        result = self.child(
            """import time
from ds41_deadline import InferenceDeadline
watchdog=InferenceDeadline(.1,grace=.1)
watchdog.arm();watchdog.cancel()
time.sleep(.25)
print("survived")
"""
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "survived")

    def test_failed_event_write_cannot_disable_deadline(self):
        with tempfile.TemporaryDirectory() as root:
            # A directory is an invalid event destination, even as root.
            result = self.child(
                f"""import ctypes
from ds41_deadline import InferenceDeadline
watchdog=InferenceDeadline(.2,grace=.1,event_path={root!r})
watchdog.arm()
ctypes.CDLL(None).sleep(5)
"""
            )
            self.assertEqual(result.returncode, -signal.SIGTERM, result.stderr)

    def test_normal_parent_exit_and_bad_arguments(self):
        from ds41_deadline import InferenceDeadline

        for value in (0, -1, 3601):
            with self.assertRaises(ValueError):
                InferenceDeadline(value)
        result = self.child(
            """from ds41_deadline import InferenceDeadline
watchdog=InferenceDeadline(.1,grace=.1)
watchdog.arm()
"""
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
