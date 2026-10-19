"""Initial compact selection preserves evidence, usage and residency gates."""

from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest
from ds41_artifacts import ArtifactKey
from ds41_calibration_policy import CalibrationLimits
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_initial_tiers import LocalInitialTiers


class InitialTierTests(unittest.TestCase):
    def test_residence_deferral_retries_without_requiring_another_calibration(self):
        self.policy.min_residence = 60
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "minimum_residence"
        )
        self.assertEqual(self.policy.stats()["pending_nominations"], 1)
        self.now = 161
        self.policy.tick()
        self.assertEqual(len(self.calls), 1)
        self.manifest.publish(self.candidate, expected=self.native)
        self.policy.tick()
        self.assertEqual(self.policy.stats()["pending_nominations"], 0)
        self.assertEqual(self.policy.stats()["retired_nominations"], 1)

    def test_deferred_evidence_expires_and_cannot_be_reactivated(self):
        self.transitions.paused = True
        self.policy.consider(self.report)
        self.now = 1101
        self.transitions.paused = False
        self.policy.tick()
        self.assertFalse(self.calls)
        self.assertEqual(self.policy.stats()["pending_nominations"], 0)
        self.assertEqual(self.policy.stats()["expired_nominations"], 1)

    def test_cold_native_retry_has_a_backoff(self):
        stage = self.transitions.stage
        self.transitions.stage = lambda *args, **options: None
        self.policy.consider(self.report)
        self.transitions.stage = stage
        self.now = 106
        self.policy.tick()
        self.assertFalse(self.calls)
        self.now = 111
        self.policy.tick()
        self.assertEqual(len(self.calls), 1)

    def test_nomination_metadata_is_bounded_and_pressure_recovery_retries(self):
        self.transitions.paused = True
        self.policy.max_candidates = 2
        for expert in (1, 2, 3):
            key = ("main", 0, expert)
            baseline = ExpertVersion(
                key,
                replace(self.baseline.artifact, expert=expert),
                self.baseline.record_id,
            )
            candidate = ExpertVersion(
                key,
                replace(self.candidate.artifact, expert=expert),
                self.candidate.record_id,
            )
            report = self.report | dict(
                key=key,
                assigned=asdict(ExpertVersion(key)),
                baseline=asdict(baseline),
                candidate=asdict(candidate),
            )
            self.policy.consider(report)
        self.assertEqual(self.policy.stats()["pending_nominations"], 2)
        self.assertEqual(self.policy.stats()["dropped_nominations"], 1)
        self.assertEqual(
            list(self.policy.nominations), [("main", 0, 2), ("main", 0, 3)]
        )
        self.transitions.paused = False
        self.policy.tick()
        self.assertEqual(len(self.calls), 2)

    def setUp(self):
        self.now = 100.0
        self.key = ("main", 0, 1)
        self.native = ExpertVersion(self.key)
        self.baseline = ExpertVersion(
            self.key, ArtifactKey("a" * 64, "b" * 64, *self.key, "codec-v1"), "c" * 64
        )
        self.candidate = ExpertVersion(
            self.key,
            replace(self.baseline.artifact, calibration_sha256="d" * 64),
            "e" * 64,
        )
        self.manifest = PrecisionManifest(clock=lambda: self.now)
        self.now = 105.0
        self.calls = []
        self.transitions = SimpleNamespace(paused=False, pending={}, max_pending=2)

        def stage(target, **options):
            self.calls.append((target, options))
            self.transitions.pending[target.key] = object()
            return object()

        self.transitions.stage = stage
        self.retention = SimpleNamespace(preferred=lambda count: [])
        self.limits = CalibrationLimits(max_age_seconds=1000)
        self.policy = LocalInitialTiers(
            self.manifest,
            self.transitions,
            source_identity="a" * 64,
            limits=self.limits,
            clock=lambda: self.now,
            retention=self.retention,
            size_estimator=lambda target: (18, 11),
            capacity_estimator=lambda: 2,
            min_residence_seconds=0,
        )
        self.report = dict(
            status="evaluated",
            decision="local_candidate",
            coverage_reason=None,
            key=self.key,
            assigned=asdict(self.native),
            baseline=asdict(self.baseline),
            candidate=asdict(self.candidate),
            initial_choice="candidate",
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

    def test_native_assignment_stages_a_smaller_locally_eligible_version(self):
        result = self.policy.consider(self.report)
        self.assertEqual(result["status"], "staged")
        self.assertEqual(result["saved_payload_bytes"], 7)
        self.assertEqual(
            self.calls,
            [
                (
                    self.candidate,
                    dict(expected=self.native, require_resident=True, deadline=1100.0),
                )
            ],
        )
        self.assertEqual(self.manifest.snapshot().epoch, 0)
        self.assertEqual(self.manifest.snapshot().version(self.key), self.native)

    def test_exact_uniform_baseline_is_eligible_without_fictitious_improvement(self):
        zero = dict(all=0.0, older=0.0, recent=0.0)
        report = self.report | dict(
            decision="reject_no_improvement",
            baseline_nmse=zero,
            candidate_nmse=zero,
            initial_choice="baseline",
        )
        self.assertEqual(self.policy.consider(report)["status"], "staged")
        self.assertEqual(self.calls[0][0], self.baseline)

    def test_bad_quality_missing_assignment_and_false_nomination_fail_closed(self):
        errors = dict(all=0.2, older=0.2, recent=0.2)
        rejected = self.report | dict(
            baseline_nmse=errors, candidate_nmse=errors, initial_choice=None
        )
        self.assertEqual(
            self.policy.consider(rejected)["reason"], "no_eligible_initial_tier"
        )
        wrong = self.report | dict(initial_choice="baseline")
        self.assertEqual(self.policy.consider(wrong)["reason"], "invalid_evidence")
        missing = self.report.copy()
        del missing["assigned"]
        self.assertEqual(self.policy.consider(missing)["reason"], "invalid_evidence")
        self.assertFalse(self.calls)

    def test_changed_compact_or_hot_native_assignment_is_not_replaced(self):
        self.retention.preferred = lambda count: [self.native]
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "preferred_native"
        )
        self.retention.preferred = lambda count: []
        self.manifest.publish(self.baseline, expected=self.native)
        self.assertEqual(self.policy.consider(self.report)["reason"], "stale_baseline")
        self.assertEqual(
            self.policy.consider(self.report | dict(assigned=asdict(self.baseline)))[
                "reason"
            ],
            "not_native_assignment",
        )
        self.assertFalse(self.calls)

    def test_minimum_residence_uses_actual_publication_time(self):
        self.policy.min_residence = 60
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "minimum_residence"
        )
        self.now = 161.0
        self.assertEqual(self.policy.consider(self.report)["status"], "staged")
        self.manifest.publish(self.baseline, expected=self.native)
        self.now = 200.0
        self.manifest.publish(self.native, expected=self.baseline)
        self.transitions.pending.clear()
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "minimum_residence"
        )
        self.now = 261.0
        self.assertEqual(self.policy.consider(self.report)["status"], "staged")

    def test_byte_savings_and_pressure_are_real_admission_conditions(self):
        for sizes, reason in (
            ((18, 18), "no_byte_saving"),
            ((18, 20), "no_byte_saving"),
            ((18, True), "invalid_byte_estimate"),
        ):
            self.policy.size_estimator = lambda target: sizes
            self.assertEqual(self.policy.consider(self.report)["reason"], reason)
        self.policy.size_estimator = lambda target: (18, 11)
        self.transitions.paused = True
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "transition_unavailable"
        )
        self.transitions.paused = False
        self.transitions.stage = lambda *args, **options: None
        self.assertEqual(
            self.policy.consider(self.report)["reason"], "not_resident_or_stale"
        )
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
