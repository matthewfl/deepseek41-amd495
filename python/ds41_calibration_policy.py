"""Conservative local calibration checks; not a model-quality certification."""

from dataclasses import dataclass
import hashlib
import math
import time


@dataclass(frozen=True)
class CalibrationLimits:
    min_training: int = 8
    min_validation: int = 8
    min_requests: int = 2
    max_age_seconds: float = 86400
    max_nmse: float = 0.05
    min_relative_improvement: float = 0.02
    max_cohort_regression: float = 1.02

    def __post_init__(self):
        if (
            min(self.min_training, self.min_validation, self.min_requests) < 1
            or self.min_validation < 2
            or self.max_age_seconds <= 0
            or not 0 < self.max_nmse < 1
            or not 0 <= self.min_relative_improvement < 1
            or self.max_cohort_regression < 1
            or not all(
                math.isfinite(v)
                for v in (
                    self.max_age_seconds,
                    self.max_nmse,
                    self.min_relative_improvement,
                    self.max_cohort_regression,
                )
            )
        ):
            raise ValueError("invalid local calibration limits")

    def coverage(self, key, training, validation, *, now=None):
        now = time.monotonic() if now is None else now
        if not math.isfinite(now):
            return "invalid_or_stale_samples"
        if len(training) < self.min_training or len(validation) < self.min_validation:
            return "insufficient_rows"
        for split, rows in (("training", training), ("validation", validation)):
            if any(
                s.expert != key
                or s.split != split
                or not math.isfinite(s.captured_at)
                or now - s.captured_at > self.max_age_seconds
                or s.captured_at > now + 1
                for s in rows
            ):
                return "invalid_or_stale_samples"
            if any(
                s.width <= 0
                or s.width % 32
                or len(s.values) != s.width * 2
                or not math.isfinite(s.routing)
                or s.routing < 0
                for s in rows
            ):
                return "invalid_sample_payload"
            if len({s.request_hash for s in rows}) < self.min_requests:
                return "insufficient_requests"
            if len({hashlib.sha256(s.values).digest() for s in rows}) < len(rows):
                return "duplicate_inputs"
        if {s.request_hash for s in training} & {s.request_hash for s in validation}:
            return "request_leakage"
        if {hashlib.sha256(s.values).digest() for s in training} & {
            hashlib.sha256(s.values).digest() for s in validation
        }:
            return "input_leakage"
        if len({s.width for s in (*training, *validation)}) != 1:
            return "mixed_input_shapes"
        return None

    def decide(self, baseline, candidate):
        """Errors include complete FFN and routing, with two held-out cohorts."""
        names = ("all", "older", "recent")
        values = [errors[name] for errors in (baseline, candidate) for name in names]
        if not all(math.isfinite(v) and v >= 0 for v in values):
            return "reject_nonfinite_error"
        if (
            candidate["all"] > self.max_nmse
            or max(candidate["older"], candidate["recent"]) > self.max_nmse
        ):
            return "reject_absolute_error"
        if any(
            candidate[name] > baseline[name] * self.max_cohort_regression + 1e-12
            for name in ("older", "recent")
        ):
            return "reject_heldout_regression"
        if baseline["all"] <= 1e-12 or candidate["all"] > baseline["all"] * (
            1 - self.min_relative_improvement
        ):
            return "reject_no_improvement"
        return "local_candidate"

    def initial_choice(self, baseline, candidate):
        """Choose a locally eligible initial tier; no improvement over zero required.

        Both alternatives were scored against native execution. Prefer the
        weighted candidate only when the usual refinement screen accepts it;
        otherwise keep a qualifying uniform baseline. Neither is model approval.
        """

        def eligible(errors):
            values = [errors[name] for name in ("all", "older", "recent")]
            return all(
                type(value) in (int, float)
                and math.isfinite(value)
                and 0 <= value <= self.max_nmse
                for value in values
            )

        if (
            eligible(candidate)
            and self.decide(baseline, candidate) == "local_candidate"
        ):
            return "candidate"
        if eligible(baseline):
            return "baseline"
        return None
