"""Opt-in native-to-compact assignment using fresh local evidence and residency.

Only immutable main-model FP2 candidates with an actual byte saving qualify.
Hot native experts and recently published assignments are left unchanged.
Local error limits remain a proxy; this is not model-quality certification.
"""

import math
from collections import OrderedDict
from dataclasses import dataclass
from ds41_expert_versions import ExpertVersion
from ds41_refinement import LocalRefinements


@dataclass
class Nomination:
    assigned: ExpertVersion
    target: ExpertVersion
    deadline: float
    choice: str
    saved_bytes: int
    last_attempt: float = float("-inf")


class LocalInitialTiers(LocalRefinements):
    def __init__(
        self,
        manifest,
        transitions,
        *,
        retention,
        size_estimator,
        capacity_estimator,
        min_residence_seconds=60,
        max_candidates=64,
        retry_seconds=5,
        **options
    ):
        if (
            not callable(size_estimator)
            or not callable(capacity_estimator)
            or not callable(getattr(retention, "preferred", None))
            or type(min_residence_seconds) not in (int, float)
            or not math.isfinite(min_residence_seconds)
            or min_residence_seconds < 0
            or type(max_candidates) is not int
            or not 1 <= max_candidates <= 15360
            or type(retry_seconds) not in (int, float)
            or not math.isfinite(retry_seconds)
            or retry_seconds <= 0
        ):
            raise ValueError(
                "initial tiers require usage, byte estimates and a finite residence interval"
            )
        super().__init__(manifest, transitions, **options)
        self.retention = retention
        self.size_estimator, self.capacity_estimator = (
            size_estimator,
            capacity_estimator,
        )
        self.min_residence = min_residence_seconds
        self.max_candidates, self.retry = max_candidates, retry_seconds
        self.nominations = OrderedDict()
        self.dropped = self.expired = self.retired = 0

    def consider(self, report):
        checked = self._checked_report(report)
        if checked is None:
            return self.last
        baseline, candidate, deadline = checked
        try:
            raw = report["assigned"]
            if raw["artifact"] is not None:
                return self._skip("not_native_assignment")
            assigned = ExpertVersion(
                tuple(raw["key"]), raw["artifact"], raw["record_id"]
            )
            choice = self.limits.initial_choice(
                report["baseline_nmse"], report["candidate_nmse"]
            )
            if assigned.artifact is not None or assigned.key != baseline.key:
                return self._skip("not_native_assignment")
            if choice is None:
                return self._skip("no_eligible_initial_tier")
            if report["initial_choice"] != choice:
                return self._skip("invalid_evidence")
            target = baseline if choice == "baseline" else candidate
        except (KeyError, TypeError, ValueError, AttributeError):
            return self._skip("invalid_evidence")
        if self.manifest.snapshot().version(assigned.key) != assigned:
            return self._skip("stale_baseline")
        try:
            native_bytes, compact_bytes = self.size_estimator(target)
            if any(type(v) is not int or v <= 0 for v in (native_bytes, compact_bytes)):
                return self._skip("invalid_byte_estimate")
            if compact_bytes >= native_bytes:
                return self._skip("no_byte_saving")
        except (MemoryError, RuntimeError, ValueError, TypeError, AttributeError):
            self.errors += 1
            return self._skip("estimate_failed")
        self.nominations[assigned.key] = Nomination(
            assigned, target, deadline, choice, native_bytes - compact_bytes
        )
        self.nominations.move_to_end(assigned.key)
        while len(self.nominations) > self.max_candidates:
            self.nominations.popitem(last=False)
            self.dropped += 1
        return self._attempt(assigned.key)

    def _attempt(self, key):
        nomination = self.nominations[key]
        now = self.clock()
        if now >= nomination.deadline:
            del self.nominations[key]
            self.expired += 1
            return self._skip("expired_nomination")
        current = self.manifest.snapshot().version(key)
        if current != nomination.assigned:
            del self.nominations[key]
            self.retired += 1
            if current == nomination.target:
                self.last = dict(
                    status="assigned",
                    key=key,
                    target_record=current.record_id,
                    saved_payload_bytes=nomination.saved_bytes,
                )
                return self.last
            return self._skip("stale_baseline")
        age = now - self.manifest.changed_at(key)
        if not math.isfinite(age) or age < self.min_residence:
            return self._skip("minimum_residence")
        if now - nomination.last_attempt < self.retry:
            return self._skip("retry_hold")
        if (
            self.transitions.paused
            or key in self.transitions.pending
            or len(self.transitions.pending) >= self.transitions.max_pending
        ):
            return self._skip("transition_unavailable")
        try:
            capacity = self.capacity_estimator()
            if type(capacity) is not int or not 0 <= capacity <= 15360:
                return self._skip("invalid_byte_estimate")
            if any(v.key == key for v in self.retention.preferred(capacity)):
                nomination.last_attempt = now
                return self._skip("preferred_native")
        except (MemoryError, RuntimeError, ValueError, TypeError, AttributeError):
            self.errors += 1
            nomination.last_attempt = now
            return self._skip("estimate_failed")
        result = self._stage(
            nomination.assigned, nomination.target, nomination.deadline
        )
        if result["status"] == "staged":
            nomination.last_attempt = now
            result["saved_payload_bytes"] = nomination.saved_bytes
            result["choice"] = nomination.choice
        elif result["reason"] in ("stage_failed", "not_resident_or_stale"):
            nomination.last_attempt = now
        return result

    def tick(self):
        """Bounded fair retries at accepted or idle owner boundaries."""
        for key in list(self.nominations)[:8]:
            self.nominations.move_to_end(key)
            self._attempt(key)

    def stats(self):
        return super().stats() | dict(
            direction="native_to_locally_eligible_compact",
            min_residence_seconds=self.min_residence,
            pending_nominations=len(self.nominations),
            max_candidates=self.max_candidates,
            dropped_nominations=self.dropped,
            expired_nominations=self.expired,
            retired_nominations=self.retired,
            nominations=[
                dict(
                    key=key,
                    target_record=item.target.record_id,
                    deadline=item.deadline,
                    choice=item.choice,
                    saved_payload_bytes=item.saved_bytes,
                )
                for key, item in self.nominations.items()
            ],
        )
