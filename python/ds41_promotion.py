"""Usage-driven upward precision staging; no automatic lower-quality selection."""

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
        clock=time.monotonic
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
        for preferred in self.retention.preferred(count):
            if len(self.transitions.pending) >= self.transitions.max_pending:
                break
            key = preferred.key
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
            staged=self.staged, stage_errors=self.failed, direction="native_only"
        )
