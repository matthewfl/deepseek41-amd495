import threading
import unittest
import tempfile
import json
from pathlib import Path
from concurrent.futures import Future
from types import SimpleNamespace
from ds41_artifacts import ArtifactKey
from ds41_expert_versions import PrecisionManifest
from ds41_idle import IdleCalibration


class IdleTests(unittest.TestCase):
    def test_live_evaluation_callback_follows_persistence_before_retirement(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "latest.json"
            called = []

            def consider(report):
                self.assertEqual(json.loads(path.read_text()), report)
                called.append(report)

            c = self.setup_controller(report_path=path, on_evaluation=consider)
            self.samples.retire_focus = lambda key: self.assertEqual(len(called), 1)
            self.cal.job = object()

            def finish():
                self.cal.job = None
                return dict(
                    status="evaluated",
                    key=("main", 0, 1),
                    decision="reject_absolute_error",
                )

            self.cal.step = finish
            self.now = 3
            c.tick(idle=True, allow_background=True)
            self.assertEqual(len(called), 1)
            self.assertEqual(self.manifest.snapshot().epoch, 0)

    def test_error_hints_match_immutable_version_and_expire(self):
        from dataclasses import asdict
        from ds41_expert_versions import ExpertVersion

        c = self.setup_controller()
        key = ("main", 0, 1)
        baseline = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        candidate = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1", "d" * 64), "e" * 64
        )
        c._record_evaluation(
            dict(
                key=key,
                baseline=asdict(baseline),
                candidate=asdict(candidate),
                baseline_nmse=dict(all=0.3, older=0.31, recent=0.29),
                candidate_nmse=dict(all=0.2, older=0.21, recent=0.19),
            )
        )
        self.assertEqual(c.estimated_error(baseline), 0.31)
        self.assertEqual(c.estimated_error(candidate), 0.21)
        c._record_evaluation(
            dict(
                key=key,
                baseline=asdict(baseline),
                baseline_nmse=dict(all=0.01, older=0.01, recent=0.01),
                coverage_reason="invalid_or_stale_samples",
            )
        )
        self.assertIsNone(c.estimated_error(baseline))
        c._record_evaluation(
            dict(
                key=key,
                baseline=asdict(baseline),
                candidate=asdict(candidate),
                baseline_nmse=dict(all=0.3, older=0.31, recent=0.29),
                candidate_nmse=dict(all=0.2, older=0.21, recent=0.19),
            )
        )
        self.assertIsNone(
            c.estimated_error(ExpertVersion(key, baseline.artifact, "f" * 64))
        )
        self.now = 86401
        self.assertIsNone(c.estimated_error(candidate))
        self.now = 1
        c._record_evaluation(
            dict(
                key=key,
                candidate=asdict(candidate),
                candidate_nmse=dict(all=0.1, older=float("nan"), recent=0.2),
            )
        )
        self.assertIsNone(c.estimated_error(candidate))
        self.assertEqual(self.manifest.snapshot().epoch, 0)

    def setup_controller(self, **options):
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
            begin=lambda version, **options: setattr(self.cal, "job", version),
            cancel=lambda: setattr(self.cal, "job", None),
            step=lambda: {"status": "working"},
        )
        self.manifest = PrecisionManifest()
        return IdleCalibration(
            self.cal, self.manifest, clock=lambda: self.now, **options
        )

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

    def test_evaluation_remains_visible_and_is_persisted_after_idle_poll(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "latest.json"
            c = self.setup_controller(report_path=path)
            self.now = 3
            self.cal.job = object()

            def finish():
                self.cal.job = None
                return dict(
                    status="evaluated",
                    decision="reject_nonfinite_error",
                    candidate_nmse={"all": float("nan")},
                    publication_authorized=False,
                )

            self.cal.step = finish
            c.tick(idle=True, allow_background=True)
            self.cal.limits.coverage = lambda *args: "insufficient_rows"
            self.now = 9
            c.tick(idle=True, allow_background=True)
            self.assertEqual(c.last["status"], "idle")
            self.assertEqual(
                c.stats()["latest_evaluation"]["decision"], "reject_nonfinite_error"
            )
            saved = json.loads(path.read_text())
            self.assertEqual(saved["candidate_nmse"]["all"], "nan")
            self.assertFalse(saved["publication_authorized"])
            self.assertEqual(len(c.stats()["recent_evaluations"]), 1)
            self.assertEqual(list(Path(root).iterdir()), [path])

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

    def test_evaluation_retires_focused_samples_after_recording(self):
        c = self.setup_controller()
        retired = []
        self.samples.retire_focus = lambda key: retired.append(
            (key, c.latest_evaluation is not None)
        )
        self.cal.job = object()

        def finish():
            self.cal.job = None
            return dict(
                status="evaluated", key=("main", 0, 1), decision="reject_absolute_error"
            )

        self.cal.step = finish
        self.now = 3
        c.tick(idle=True, allow_background=True)
        self.assertEqual(retired, [(["main", 0, 1], True)])
        self.assertEqual(self.manifest.snapshot().epoch, 0)

    def test_latest_reports_survive_for_each_expert_without_publication(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.setup_controller(report_path=Path(root) / "latest.json")
            for layer, expert, error in ((0, 1, 0.2), (39, 383, 0.3), (0, 1, 0.1)):
                c._record_evaluation(
                    dict(
                        key=("main", layer, expert),
                        candidate_nmse={"all": error},
                        publication_authorized=False,
                    )
                )
            reports = Path(root) / "idle-evaluations"
            self.assertEqual(len(list(reports.iterdir())), 2)
            self.assertEqual(
                json.loads((reports / "main-0-1.json").read_text())["candidate_nmse"][
                    "all"
                ],
                0.1,
            )
            self.assertEqual(
                json.loads((reports / "main-39-383.json").read_text())[
                    "candidate_nmse"
                ]["all"],
                0.3,
            )
            self.assertEqual(self.manifest.snapshot().epoch, 0)
            self.setup_controller(report_path=Path(root) / "latest.json")
            self.assertFalse(
                json.loads((reports / "main-0-1.json").read_text())[
                    "publication_authorized"
                ]
            )

    def test_report_paths_require_bounded_expert_keys(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.setup_controller(report_path=Path(root) / "latest.json")
            for key in (
                ("../outside", 0, 0),
                ("main", 40, 0),
                ("main", 0, -1),
                ("main", True, 0),
            ):
                with self.assertRaises(ValueError):
                    c._record_evaluation(dict(key=key))
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_slow_jobs_do_not_starve_later_experts(self):
        c = self.setup_controller()
        keys = [("main", layer, 1) for layer in (0, 20, 39)]
        self.samples.buckets = {(key, "training"): {} for key in keys}
        selected = []

        def request(key):
            selected.append(key)
            return self.ticket

        self.service.request = request
        for _ in range(4):
            # Simulate work/foreground gaps exceeding every expert's cooldown.
            self.now += 400
            c.tick(idle=True, allow_background=True)
            c.tick(idle=False, allow_background=True)
        self.assertEqual(selected, keys + keys[:1])
        self.assertEqual(c.stats()["scan_after"], keys[0])
        self.assertEqual(self.manifest.snapshot().epoch, 0)

    def test_scan_cursor_survives_sample_eviction(self):
        c = self.setup_controller()
        keys = [("main", layer, 1) for layer in (0, 20, 39)]
        self.samples.buckets = {(key, "training"): {} for key in keys}
        self.now = 3
        c.tick(idle=True, allow_background=True)
        self.assertEqual(c.key, keys[0])
        c.tick(idle=False, allow_background=True)
        del self.samples.buckets[(keys[0], "training")]
        self.now = 403
        c.tick(idle=True, allow_background=True)
        self.assertEqual(c.key, keys[1])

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
