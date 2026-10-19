"""Usage-driven upward precision staging; no automatic lower-quality selection."""

from ds41_expert_versions import ExpertVersion


class NativePromotions:
    def __init__(self, retention, manifest, transitions, *, candidates=32):
        if type(candidates) is not int or not 1 <= candidates <= 15360:
            raise ValueError("bounded promotion candidate count required")
        self.retention, self.manifest, self.transitions = (
            retention,
            manifest,
            transitions,
        )
        self.candidates = candidates
        self.staged = 0

    def tick(self):
        # Caller runs only at an accepted owner boundary, outside verification.
        if self.transitions.paused:
            return
        snapshot = self.manifest.snapshot()
        for preferred in self.retention.preferred(self.candidates):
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
            job = self.transitions.stage(ExpertVersion(key), require_resident=True)
            self.staged += int(job is not None)

    def stats(self):
        return dict(staged=self.staged, direction="native_only")
