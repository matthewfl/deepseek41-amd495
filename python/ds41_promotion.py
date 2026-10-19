"""Usage/error-driven native upgrades; no automatic lower-quality selection."""

import math
import time
from ds41_expert_versions import ExpertVersion


class NativePromotions:
    def __init__(
        self,
        retention,
        manifest,
        transitions,
        *,
        candidates=15360,
        retry_seconds=30,
        clock=time.monotonic,
        quality_estimator=None,
        min_residence_seconds=0,
    ):
        if type(candidates) is not int or not 1 <= candidates <= 15360:
            raise ValueError("bounded promotion candidate count required")
        self.retention, self.manifest, self.transitions = (
            retention,
            manifest,
            transitions,
        )
        if not math.isfinite(retry_seconds) or retry_seconds <= 0:
            raise ValueError("positive promotion retry interval required")
        self.retry, self.clock = retry_seconds, clock
        self.attempted = {}
        self.failed = 0
        self.candidates = candidates
        self.staged = 0
        if quality_estimator is not None and (
            not callable(quality_estimator)
            or not callable(getattr(retention, "scores", None))
        ):
            raise ValueError("quality ranking requires an estimator and usage scores")
        self.quality_estimator = quality_estimator
        self.quality_errors = 0
        self.zero_benefit_skips = 0
        if (
            type(min_residence_seconds) not in (int, float)
            or not math.isfinite(min_residence_seconds)
            or min_residence_seconds < 0
        ):
            raise ValueError("finite nonnegative residence interval required")
        self.min_residence = min_residence_seconds

    def tick(self, *, capacity=None):
        # Caller runs only at an accepted owner boundary, outside verification.
        if capacity is not None and (type(capacity) is not int or capacity < 0):
            raise ValueError("nonnegative hot-set capacity required")
        if self.transitions.paused:
            return
        snapshot = self.manifest.snapshot()
        if not any(v.artifact is not None for v in snapshot.versions.values()):
            return
        now = self.clock()
        count = self.candidates if capacity is None else min(capacity, self.candidates)
        preferred_versions = self.retention.preferred(count)
        if self.quality_estimator is not None:
            scores = self.retention.scores()
            ranked = []
            for index, preferred in enumerate(preferred_versions):
                current = snapshot.version(preferred.key)
                if current.artifact is None:
                    continue
                try:
                    error = self.quality_estimator(current)
                    if error is None:
                        error = 1.0  # Conservative unknown-error fallback.
                    if (
                        type(error) not in (int, float)
                        or not math.isfinite(error)
                        or error < 0
                    ):
                        raise ValueError("invalid expert error estimate")
                except Exception:
                    self.quality_errors += 1
                    error = 1.0
                if error == 0:
                    self.zero_benefit_skips += 1
                    continue
                # All supported main FP2S experts have the same incremental
                # native payload cost, so its denominator cancels here.
                ranked.append(
                    (-scores.get(preferred.key[1:], 0) * error, index, preferred)
                )
            preferred_versions = [
                item[2] for item in sorted(ranked, key=lambda item: item[:2])
            ]
        for preferred in preferred_versions:
            if len(self.transitions.pending) >= self.transitions.max_pending:
                break
            key = preferred.key
            if (
                self.min_residence
                and now - self.manifest.changed_at(key) < self.min_residence
            ):
                continue
            if (
                key in self.transitions.pending
                or snapshot.version(key).artifact is None
            ):
                continue
            # Continue serving the already-resident compact version during IO.
            # A cold old version is skipped rather than synchronously loaded.
            if now - self.attempted.get(key, float("-inf")) < self.retry:
                continue
            try:
                job = self.transitions.stage(ExpertVersion(key), require_resident=True)
            except (MemoryError, RuntimeError):
                self.failed += 1
                self.attempted[key] = now
                continue
            if job is not None:
                self.attempted[key] = now
                self.staged += 1

    def stats(self):
        return dict(
            staged=self.staged,
            stage_errors=self.failed,
            direction="native_only",
            quality_ranked=self.quality_estimator is not None,
            quality_errors=self.quality_errors,
            min_residence_seconds=self.min_residence,
            zero_benefit_skips=self.zero_benefit_skips,
        )
