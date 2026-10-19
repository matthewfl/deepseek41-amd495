"""Experimental local-error-gated replacement of an already compact expert.

This does not choose native-to-compact downgrades or certify model quality.
Only a live calibration report can nominate a same-codec refinement. Loading is
asynchronous; normal owner boundaries perform the eventual guarded publication.
"""

from collections import Counter
from dataclasses import asdict
import math
import time
from ds41_artifacts import ArtifactKey, valid_hash
from ds41_calibration_policy import CalibrationLimits
from ds41_expert_versions import ExpertVersion


class LocalRefinements:
    def __init__(
        self,
        manifest,
        transitions,
        *,
        source_identity,
        limits=None,
        clock=time.monotonic
    ):
        if not valid_hash(source_identity):
            raise ValueError("checkpoint source identity required")
        self.manifest, self.transitions = manifest, transitions
        self.source_identity = source_identity
        self.limits = limits or CalibrationLimits()
        if not isinstance(self.limits, CalibrationLimits):
            raise ValueError("calibration limits required")
        self.clock = clock
        self.staged = self.errors = 0
        self.skipped = Counter()
        self.last = None

    def _skip(self, reason):
        self.skipped[reason] += 1
        self.last = dict(status="skipped", reason=reason)
        return self.last

    def _checked_report(self, report):
        """Shared live-evidence checks; a nomination is not global approval."""
        if not isinstance(report, dict):
            self._skip("invalid_evidence")
            return None
        try:

            def version(label):
                raw = report[label]
                return ExpertVersion(
                    tuple(raw["key"]), ArtifactKey(**raw["artifact"]), raw["record_id"]
                )

            before, after = version("baseline"), version("candidate")
            now = self.clock()
            oldest, completed = report["oldest_sample_at"], report["completed_at"]
            deadline = oldest + self.limits.max_age_seconds
            if (
                report["status"] != "evaluated"
                or report.get("coverage_reason") is not None
                or report["limits"] != asdict(self.limits)
                or before == after
                or before.key != after.key
                or tuple(report["key"]) != before.key
                or before.key[0] != "main"
                or not 0 <= before.key[1] < 40
                or not 0 <= before.key[2] < 384
                or before.artifact.source_identity != self.source_identity
                or after.artifact.source_identity != self.source_identity
                or before.artifact.source_sha256 != after.artifact.source_sha256
                or before.artifact.codec != after.artifact.codec
                or after.artifact.calibration_sha256 == "none"
                or not all(
                    type(v) in (int, float) and math.isfinite(v)
                    for v in (now, oldest, completed)
                )
                or not oldest <= completed <= now + 1
                or now >= deadline
                or not math.isfinite(deadline)
                or any(
                    type(report[name]) is not int or report[name] < minimum
                    for name, minimum in (
                        ("training_rows", self.limits.min_training),
                        ("validation_rows", self.limits.min_validation),
                        ("training_requests", self.limits.min_requests),
                        ("validation_requests", self.limits.min_requests),
                    )
                )
                or not valid_hash(report["training_signature"])
                or not valid_hash(report["validation_signature"])
                or report["training_signature"] == report["validation_signature"]
                or any(
                    type(report[label][name]) not in (int, float)
                    or not math.isfinite(report[label][name])
                    or report[label][name] < 0
                    for label in ("baseline_nmse", "candidate_nmse")
                    for name in ("all", "older", "recent")
                )
            ):
                self._skip("invalid_evidence")
                return None
        except (KeyError, TypeError, ValueError, AttributeError):
            self._skip("invalid_evidence")
            return None
        return before, after, deadline

    def consider(self, report):
        """Called on the owner immediately after a live report is persisted."""
        if isinstance(report, dict) and report.get("decision") != "local_candidate":
            return self._skip("not_local_candidate")
        checked = self._checked_report(report)
        if checked is None:
            return self.last
        before, after, deadline = checked
        if (
            self.limits.decide(report["baseline_nmse"], report["candidate_nmse"])
            != "local_candidate"
        ):
            return self._skip("invalid_evidence")
        return self._stage(before, after, deadline)

    def _stage(self, before, after, deadline):
        if self.manifest.snapshot().version(before.key) != before:
            return self._skip("stale_baseline")
        if (
            self.transitions.paused
            or before.key in self.transitions.pending
            or len(self.transitions.pending) >= self.transitions.max_pending
        ):
            return self._skip("transition_unavailable")
        try:
            job = self.transitions.stage(
                after, expected=before, require_resident=True, deadline=deadline
            )
        except (MemoryError, RuntimeError, ValueError):
            self.errors += 1
            return self._skip("stage_failed")
        if job is None:
            return self._skip("not_resident_or_stale")
        self.staged += 1
        self.last = dict(
            status="staged",
            key=before.key,
            baseline_record=before.record_id,
            candidate_record=after.record_id,
            deadline=deadline,
        )
        return self.last

    def stats(self):
        return dict(
            staged=self.staged,
            stage_errors=self.errors,
            skipped=dict(self.skipped),
            last=self.last,
            direction="same_codec_compact_refinement",
            scope="Experimental local expert-error gate; no global model-quality approval",
        )
