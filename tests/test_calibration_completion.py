"""Final calibration decisions revalidate immutable sample snapshots on CPU."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from ds41_artifacts import ArtifactKey
from ds41_calibration import ExpertCalibration
from ds41_calibration_policy import CalibrationLimits
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_refinement import LocalRefinements
from ds41_samples import ExpertSample


class CompletionTests(unittest.TestCase):
    def test_native_assignment_is_reported_with_a_separate_initial_nomination(self):
        calibration = self.calibration()
        calibration.job["assigned"] = ExpertVersion(calibration.job["key"])
        result = self.finish(calibration, 109)
        self.assertIsNone(result["assigned"]["artifact"])
        self.assertEqual(result["initial_choice"], "candidate")
        calibration = self.calibration()
        calibration.job["assigned"] = ExpertVersion(calibration.job["key"])
        result = self.finish(calibration, 111)
        self.assertIsNone(result["initial_choice"])

    def calibration(self):
        key = ("main", 0, 0)
        baseline = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        candidate = ExpertVersion(
            key,
            replace(baseline.artifact, calibration_sha256="d" * 64),
            "e" * 64,
        )

        def samples(split, offset):
            return tuple(
                ExpertSample(
                    key,
                    split + str(i % 2),
                    i,
                    0,
                    "prefill",
                    split,
                    32,
                    bytes([i + offset]) * 64,
                    1.0,
                    i,
                    100.0,
                )
                for i in range(8)
            )

        # No GPU execution: output tensors deliberately describe an otherwise
        # qualifying candidate. Only the final decision and report are tested.
        pool = SimpleNamespace(
            device=0,
            ops=SimpleNamespace(
                library=SimpleNamespace(_name=__file__), linear_kernel="reference"
            ),
        )
        calibration = ExpertCalibration(
            pool, None, None, limits=CalibrationLimits(max_age_seconds=10)
        )
        calibration.job = dict(
            key=key,
            baseline=baseline,
            candidate=candidate,
            training=samples("training", 0),
            validation=samples("validation", 20),
            reference=[torch.ones(8, 32)],
            baseline_output=[torch.full((8, 32), 1.1)],
            candidate_output=[torch.ones(8, 32)],
            charge=1024,
            gpu_steps=8,
            started=100.0,
        )
        return calibration

    def finish(self, calibration, now):
        with patch("ds41_calibration.time.monotonic", return_value=now), patch(
            "ds41_calibration.torch.cuda.get_device_name", return_value="CPU test"
        ):
            return calibration._finish()

    def test_qualifying_candidate_is_rejected_if_samples_expire_during_job(self):
        fresh = self.finish(self.calibration(), 109.0)
        stale = self.finish(self.calibration(), 111.0)
        self.assertEqual(fresh["decision"], "local_candidate")
        self.assertIsNone(fresh["coverage_reason"])
        self.assertEqual(stale["decision"], "reject_invalid_or_stale_samples")
        self.assertEqual(stale["coverage_reason"], "invalid_or_stale_samples")
        self.assertEqual(fresh["candidate_nmse"], stale["candidate_nmse"])
        self.assertEqual(stale["completed_at"], 111.0)
        self.assertEqual(stale["oldest_sample_at"], 100.0)
        self.assertFalse(stale["publication_authorized"])

    def test_completion_rechecks_request_separation(self):
        calibration = self.calibration()
        calibration.job["validation"] = tuple(
            replace(s, request_hash="training0") for s in calibration.job["validation"]
        )
        result = self.finish(calibration, 101.0)
        self.assertEqual(result["decision"], "reject_insufficient_requests")
        self.assertIsNone(calibration.job)

    def test_actual_completion_report_can_nominate_only_the_live_baseline(self):
        calibration = self.calibration()
        baseline = calibration.job["baseline"]
        manifest = PrecisionManifest()
        manifest.publish(baseline, expected=ExpertVersion(baseline.key))
        staged = []
        transitions = SimpleNamespace(
            paused=False,
            pending={},
            max_pending=2,
            stage=lambda target, **options: staged.append((target, options))
            or object(),
        )
        policy = LocalRefinements(
            manifest,
            transitions,
            source_identity="a" * 64,
            limits=calibration.limits,
            clock=lambda: 109.0,
        )
        report = self.finish(calibration, 109.0)
        self.assertEqual(policy.consider(report)["status"], "staged")
        self.assertEqual(staged[0][1]["expected"], baseline)
        self.assertEqual(staged[0][1]["deadline"], 110.0)
        self.assertEqual(manifest.snapshot().version(baseline.key), baseline)
        manifest.publish(ExpertVersion(baseline.key), expected=baseline)
        self.assertEqual(policy.consider(report)["reason"], "stale_baseline")
        self.assertEqual(len(staged), 1)


if __name__ == "__main__":
    unittest.main()
