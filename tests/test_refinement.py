"""Local refinement policy: immutable provenance, quality and live-version gates."""

from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest
from ds41_artifacts import ArtifactKey
from ds41_calibration_policy import CalibrationLimits
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_refinement import LocalRefinements


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.key = ("main", 0, 1)
        self.before = ExpertVersion(
            self.key, ArtifactKey("a" * 64, "b" * 64, *self.key, "codec-v1"), "c" * 64
        )
        self.after = ExpertVersion(
            self.key,
            replace(self.before.artifact, calibration_sha256="d" * 64),
            "e" * 64,
        )
        self.manifest = PrecisionManifest()
        self.manifest.publish(self.before, expected=ExpertVersion(self.key))
        self.calls = []
        self.transitions = SimpleNamespace(paused=False, pending={}, max_pending=2)

        def stage(target, **options):
            self.calls.append((target, options))
            job = object()
            self.transitions.pending[target.key] = job
            return job

        self.transitions.stage = stage
        self.now = 105.0
        self.limits = CalibrationLimits(max_age_seconds=10)
        self.policy = LocalRefinements(
            self.manifest,
            self.transitions,
            source_identity="a" * 64,
            limits=self.limits,
            clock=lambda: self.now,
        )
        self.report = dict(
            status="evaluated",
            decision="local_candidate",
            coverage_reason=None,
            key=self.key,
            baseline=asdict(self.before),
            candidate=asdict(self.after),
            completed_at=104.0,
            oldest_sample_at=100.0,
            limits=asdict(self.limits),
            training_rows=8,
            validation_rows=8,
            training_requests=2,
            validation_requests=2,
            training_signature="f" * 64,
            validation_signature="0" * 64,
            baseline_nmse=dict(all=0.04, older=0.04, recent=0.04),
            candidate_nmse=dict(all=0.03, older=0.03, recent=0.03),
        )

    def test_local_improvement_only_stages_with_expected_version_and_expiry(self):
        frozen = self.manifest.snapshot()
        self.assertEqual(self.policy.consider(self.report)["status"], "staged")
        self.assertEqual(
            self.calls,
            [
                (
                    self.after,
                    dict(expected=self.before, require_resident=True, deadline=110.0),
                )
            ],
        )
        self.assertEqual(self.manifest.snapshot(), frozen)
        self.assertEqual(self.policy.stats()["staged"], 1)
        self.policy.consider(self.report)
        self.assertEqual(len(self.calls), 1)

    def test_native_or_changed_baseline_cannot_be_downgraded(self):
        for current in (ExpertVersion(self.key), self.after):
            with self.subTest(current=current):
                previous = self.manifest.snapshot().version(self.key)
                self.manifest.publish(current, expected=previous)
                self.assertEqual(
                    self.policy.consider(self.report)["reason"], "stale_baseline"
                )
        self.assertFalse(self.calls)

    def test_expired_and_incomplete_reports_are_rejected(self):
        mutations = [
            {"completed_at": float("nan")},
            {"oldest_sample_at": float("-inf")},
            {"oldest_sample_at": 90.0},
            {"completed_at": 107.0},
            {"training_rows": 7},
            {"validation_rows": 7},
            {"validation_requests": 1},
            {"training_requests": True},
            {"coverage_reason": "invalid_or_stale_samples"},
            {"training_signature": "0" * 64},
            {"validation_signature": "bogus"},
            {"limits": asdict(replace(self.limits, max_nmse=0.9))},
            {"candidate_nmse": dict(all=0.08, older=0.08, recent=0.08)},
            {"candidate_nmse": dict(all=0.03, older=0.049, recent=0.01)},
            {"candidate_nmse": dict(all=0.0399, older=0.04, recent=0.0398)},
            {"candidate_nmse": dict(all=float("nan"), older=0.03, recent=0.03)},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.assertEqual(
                    self.policy.consider(self.report | mutation)["reason"],
                    "invalid_evidence",
                )
        self.assertFalse(self.calls)

    def test_source_codec_and_record_identities_must_match(self):
        for mutation in (
            {"source_identity": "f" * 64},
            {"source_sha256": "f" * 64},
            {"codec": "other-codec"},
            {"calibration_sha256": "none"},
            {"expert": 2},
        ):
            report = deepcopy(self.report)
            report["candidate"]["artifact"].update(mutation)
            self.assertEqual(self.policy.consider(report)["reason"], "invalid_evidence")
        report = deepcopy(self.report)
        report["baseline"]["artifact"] = None
        self.assertEqual(self.policy.consider(report)["reason"], "invalid_evidence")
        self.assertFalse(self.calls)

    def test_pressure_queue_capacity_and_cold_source_skip(self):
        self.transitions.paused = True
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "transition_unavailable"
        )
        self.transitions.paused = False
        self.transitions.pending = {("main", 1, 1): object(), ("main", 2, 1): object()}
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "transition_unavailable"
        )
        self.transitions.pending.clear()
        self.transitions.stage = lambda *args, **options: None
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "not_resident_or_stale"
        )
        self.assertEqual(self.policy.stats()["stage_errors"], 0)

    def test_background_stage_failure_does_not_change_manifest(self):
        def fail(*args, **options):
            raise MemoryError("transient headroom")

        self.transitions.stage = fail
        self.assertEqual(self.policy.consider(self.report)["reason"], "stage_failed")
        self.assertEqual(self.policy.stats()["stage_errors"], 1)
        self.assertEqual(self.manifest.snapshot().version(self.key), self.before)


if __name__ == "__main__":
    unittest.main()
