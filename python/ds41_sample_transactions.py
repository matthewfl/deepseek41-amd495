"""Bounded provisional sample reservoirs, published only on accepted commit.

The runtime owner serializes begin/rollback/commit. GPU copies happen through
normal lazy SampleBank admission, and provisional vectors never enter the
parent's training or validation views.
"""

from ds41_samples import SampleBank


class SampleTransactions:
    def __init__(self, parent, *, budget_bytes=16 << 20, per_transaction=1 << 20):
        if not isinstance(parent, SampleBank) or any(
            type(v) is not int or v < 1088 for v in (budget_bytes, per_transaction)
        ):
            raise ValueError("sample parent and positive bounded reservoirs required")
        self.parent = parent
        self.budget = budget_bytes
        self.per_transaction = per_transaction
        self.pending = {}
        self.reserved = 0
        self.committed = self.discarded = self.skipped = 0

    def begin(self, handle, request_id):
        if handle in self.pending:
            raise ValueError("sample transaction already exists")
        self.parent.request_identity(request_id)
        quota = min(self.per_transaction, self.budget - self.reserved)
        if quota < 1088 or self.parent.paused:
            self.skipped += 1
            return
        stage = _Stage(self.parent, request_id, quota)
        self.pending[handle] = stage
        self.reserved += quota

    def observer(self, handle):
        return self.pending.get(handle)

    def rollback(self, handle):
        stage = self.pending.get(handle)
        if stage is not None:
            self.discarded += stage.bank.stats()["retained"]
            stage.bank.clear()

    def abort(self, handle):
        self.rollback(handle)
        stage = self.pending.pop(handle, None)
        if stage is not None:
            self.reserved -= stage.bank.budget

    def commit(self, handle):
        stage = self.pending.pop(handle, None)
        if stage is None:
            return
        self.reserved -= stage.bank.budget
        # Parent admission may reject stale, duplicate, paused or low-priority
        # samples. A committed token does not require a retained sample.
        for sample in tuple(stage.bank.slots.values()):
            self.committed += self.parent.offer(
                sample.expert,
                stage.request_id,
                sample.position,
                sample.precision_epoch,
                sample.width,
                lambda sample=sample: (sample.values, sample.routing),
                phase=sample.phase,
                _selected=True,
            )
        stage.bank.clear()

    def clear_pending(self):
        """Pressure reclaim without ending verification transactions."""
        for handle in tuple(self.pending):
            self.rollback(handle)

    def close(self):
        for handle in tuple(self.pending):
            self.abort(handle)

    def stats(self):
        return dict(
            transactions=len(self.pending),
            reserved_bytes=self.reserved,
            charged_bytes=sum(s.bank.used for s in self.pending.values()),
            committed_samples=self.committed,
            discarded_samples=self.discarded,
            skipped_transactions=self.skipped,
            budget_bytes=self.budget,
        )


class _Stage:
    def __init__(self, parent, request_id, budget):
        self.parent, self.request_id = parent, request_id
        self.bank = SampleBank(
            budget_bytes=budget,
            per_stratum=parent.per_stratum,
            sample_every=parent.sample_every,
            seed=parent.seed.decode(),
        )

    @property
    def paused(self):
        if self.parent.paused:
            self.bank.clear()
            return True
        return False

    def select_rows(self, key, *args, **kwargs):
        if self.paused or not self.parent.capture_allowed(key):
            return range(0)
        return self.bank.select_rows(key, *args, **kwargs)

    def offer(self, key, request_id, *args, **kwargs):
        if request_id != self.request_id:
            raise ValueError("sample transaction request mismatch")
        if self.paused or not self.parent.capture_allowed(key):
            return False
        return self.bank.offer(key, request_id, *args, **kwargs)
