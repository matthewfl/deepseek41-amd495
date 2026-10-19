import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from ds41_artifacts import ArtifactKey
from ds41_expert_versions import PrecisionManifest
from ds41_idle import IdleCalibration


class IdleTests(unittest.TestCase):
    def setup_controller(self):
        self.now = 0
        self.future = Future()
        self.ticket = SimpleNamespace(
            future=self.future,
            result=self.future.result,
            cancel=lambda: setattr(self, "cancelled", True),
        )
        self.cancelled = False
        self.service = SimpleNamespace(
            pause=lambda: setattr(self, "paused", True),
            resume=lambda: setattr(self, "paused", False),
            request=lambda key: self.ticket,
        )
        self.samples = SimpleNamespace(
            paused=False,
            lock=threading.RLock(),
            buckets={(("main", 0, 1), "training"): {}},
            samples=lambda key, split: [split],
        )
        self.cal = SimpleNamespace(
            service=self.service,
            samples=self.samples,
            job=None,
            limits=SimpleNamespace(coverage=lambda *args: None),
            begin=lambda version: setattr(self.cal, "job", version),
            cancel=lambda: setattr(self.cal, "job", None),
            step=lambda: {"status": "working"},
        )
        self.manifest = PrecisionManifest()
        return IdleCalibration(self.cal, self.manifest, clock=lambda: self.now)

    def test_idle_initial_candidate_then_calibration_without_publication(self):
        c = self.setup_controller()
        c.tick(idle=True, allow_background=True)
        self.assertIsNone(c.ticket)
        self.now = 3
        c.tick(idle=True, allow_background=True)
        self.assertIs(c.ticket, self.ticket)
        self.future.set_result(
            SimpleNamespace(
                key=ArtifactKey("a" * 64, "b" * 64, "main", 0, 1, "codec-v1"),
                record_id="c" * 64,
            )
        )
        c.tick(idle=True, allow_background=True)
        self.assertIsNotNone(self.cal.job)
        c.tick(idle=True, allow_background=True)
        self.assertEqual(c.steps, 1)
        self.assertEqual(self.manifest.snapshot().epoch, 0)
        self.assertFalse(c.stats()["publication_authorized"])

    def test_foreground_and_pressure_cancel(self):
        c = self.setup_controller()
        self.now = 3
        c.tick(idle=True, allow_background=True)
        c.tick(idle=False, allow_background=True)
        self.assertTrue(self.cancelled and self.paused)
        self.assertIsNone(c.ticket)
        self.now = 10
        c.tick(idle=True, allow_background=False)
        self.assertEqual(c.last["reason"], "pressure")
        self.assertEqual(c.last_foreground, 10)

    def test_missing_coverage_and_worker_error(self):
        c = self.setup_controller()
        self.cal.limits.coverage = lambda *args: "insufficient_rows"
        self.now = 3
        c.tick(idle=True, allow_background=True)
        self.assertIsNone(c.ticket)
        self.cal.limits.coverage = lambda *args: None
        self.now = 9
        c.tick(idle=True, allow_background=True)
        self.future.set_exception(RuntimeError("worker failed"))
        c.tick(idle=True, allow_background=True)
        self.assertEqual(c.errors, 1)
        self.assertEqual(c.last["status"], "error")
        self.assertTrue(self.paused)
        c.close()


if __name__ == "__main__":
    unittest.main()
