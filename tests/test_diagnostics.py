import io
import threading
import unittest
from ds41_diagnostics import OwnerStackSampler


class DiagnosticsTests(unittest.TestCase):
    def test_waiting_owner_and_prompt_stop(self):
        event = threading.Event()
        owner = threading.Thread(target=event.wait, name="test-owner")
        owner.start()
        sampler = OwnerStackSampler(owner, interval=600, output=io.StringIO())
        try:
            record = sampler.sample()
            self.assertEqual(record["thread"], "test-owner")
            self.assertTrue(0 < len(record["frames"]) <= 32)
            self.assertTrue(
                all(
                    set(frame) == {"file", "line", "function"}
                    for frame in record["frames"]
                )
            )
            sampler.close()
            self.assertFalse(sampler.thread.is_alive())
        finally:
            sampler.close()
            event.set()
            owner.join(2)
        self.assertIsNone(sampler.sample())

    def test_invalid_intervals(self):
        for interval in (0, -1, 601, float("nan")):
            with self.assertRaises(ValueError):
                OwnerStackSampler(threading.current_thread(), interval=interval)
