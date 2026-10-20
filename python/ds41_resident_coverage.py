"""Explicit all-expert residency admission and IO-free precision snapshots.

No codec or quality decision is made here. The caller supplies qualified,
immutable versions and the entire model key universe. Admission happens after
startup loading and before requests. A snapshot lease must outlive its forward
or speculative transaction: changing precision during replay is incorrect.
"""

from collections import Counter
from dataclasses import dataclass
import math
import time
from ds41_expert_versions import ExpertVersion, PrecisionSnapshot, expert_key


def storage_key(reference):
    return reference.key if reference.artifact is None else reference


@dataclass
class Usage:
    count: int = 0
    last_used: float = float("-inf")
    request: object = None


class ResidentSnapshot:
    def __init__(self, owner, snapshot, leases):
        self.owner, self.snapshot, self.leases = owner, snapshot, leases
        self.closed = False

    def close(self):
        with self.owner.pool._lock:
            if self.closed:
                return
            for lease in self.leases:
                lease.close()
            self.leases.clear()
            self.owner.active_snapshots -= 1
            self.closed = True

    def __enter__(self):
        return self.snapshot

    def __exit__(self, *args):
        self.close()


class ResidentCoverage:
    def __init__(self, pool, *, clock=time.monotonic):
        self.pool, self.clock = pool, clock
        self.baselines = {}
        self.required = frozenset()
        self.usage = {}
        self.evicted = set()
        self.snapshot_fallbacks = self.severe_evictions = 0
        self.active_snapshots = 0

    def protected(self, key):
        # Called under the pool lock by ordinary trim. Never replace a pinned
        # baseline with a high-tier preference which can disappear on eviction.
        return (
            any_key(key) in self.baselines
            and storage_key(self.baselines[any_key(key)]) == key
        )

    def admit(self, versions, *, required_keys):
        versions = tuple(versions)
        required = frozenset(expert_key(key) for key in required_keys)
        if not required or any(not isinstance(v, ExpertVersion) for v in versions):
            raise ValueError("complete immutable baseline versions required")
        baselines = {v.key: v for v in versions}
        if len(baselines) != len(versions) or set(baselines) != required:
            raise ValueError("baseline must cover every required expert exactly once")
        with self.pool._lock:
            if self.pool._closed:
                raise RuntimeError("expert pool closed")
            if self.baselines:
                raise RuntimeError("resident baseline already admitted")
            payload = 0
            for ref in versions:
                value = self.pool._versions.get(storage_key(ref))
                if value is None or value.failed:
                    raise RuntimeError("all baseline experts must already be ready")
                payload += value.bytes
            if payload > self.pool.budget:
                raise MemoryError("baseline exceeds admitted expert byte budget")
            self.baselines, self.required = baselines, required
            self.usage = {key: Usage() for key in required}
            self.evicted.clear()
        return payload

    def snapshot(self, preferred):
        """Resolve available precision once; never load, wait, allocate GPU or evict.

        Snapshot pins selected upgrades and guards all baseline versions, so a
        severe pressure callback cannot invalidate a running/replayed snapshot.
        No baseline means legacy streaming mode; this API requires admission.
        """
        if not isinstance(preferred, PrecisionSnapshot):
            raise ValueError("immutable preferred snapshot required")
        leases = []
        with self.pool._lock:
            if not self.baselines:
                raise RuntimeError("resident coverage has not been admitted")
            if self.evicted:
                raise MemoryError("resident baseline incomplete after severe pressure")
            selected = dict(self.baselines)
            # Most baseline entries are compact. Visit only resident preferred
            # upgrades, not 15,360 lease objects on every decoded token.
            try:
                for cached_key, value in self.pool._versions.items():
                    key = any_key(cached_key)
                    if key not in self.required or value.failed:
                        continue
                    desired = preferred.version(key)
                    if (
                        storage_key(desired) != cached_key
                        or desired == self.baselines[key]
                    ):
                        continue
                    value.pins += 1
                    from ds41_gpu_experts import ExpertLease

                    leases.append(ExpertLease(self.pool, value))
                    selected[key] = desired
                self.snapshot_fallbacks += sum(
                    selected[key] != version
                    for key, version in preferred.versions.items()
                    if key in selected
                )
                self.active_snapshots += 1
            except BaseException:
                for lease in leases:
                    lease.close()
                raise
        return ResidentSnapshot(
            self, PrecisionSnapshot(preferred.epoch, selected), leases
        )

    def observe(self, keys, *, request_id=None):
        """Accepted routed expert occurrences; caller owns transaction rollback."""
        counts = Counter(expert_key(key) for key in keys)
        now = self.clock()
        if not math.isfinite(now):
            raise ValueError("finite monotonic usage time required")
        with self.pool._lock:
            if any(key not in self.required for key in counts):
                raise ValueError("usage outside admitted model universe")
            for key, count in counts.items():
                usage = self.usage[key]
                if now < usage.last_used:
                    raise ValueError("usage clock moved backwards")
                usage.count += count
                usage.last_used = now
                usage.request = request_id

    def handle_memory_pressure(self, *, severe=False, target_bytes=None):
        if type(severe) is not bool:
            raise ValueError("severe pressure must be explicit bool")
        if target_bytes is not None and (
            type(target_bytes) is not int or target_bytes < 0
        ):
            raise ValueError("nonnegative target byte budget required")
        with self.pool._lock:
            target = self.pool.budget if target_bytes is None else target_bytes
            if not severe:
                return dict(
                    severe=False, evicted=[], coverage_complete=not self.evicted
                )
            # Higher tiers/ordinary allocations are always reclaimed first.
            previous = self.pool.budget
            try:
                self.pool.budget = target
                self.pool._trim()
            finally:
                self.pool.budget = previous
            evicted = []
            # Never-used first; then infrequent and old. A recent token's expert
            # is not treated as cold solely because its lifetime count is low.
            now = self.clock()
            candidates = sorted(
                self.baselines,
                key=lambda key: (
                    self.usage[key].last_used > now - 60,
                    self.usage[key].count,
                    self.usage[key].last_used,
                    key,
                ),
            )
            for key in candidates:
                if self.active_snapshots:
                    break
                if self.pool._resident + self.pool._reserved <= target:
                    break
                value = self.pool._versions.get(storage_key(self.baselines[key]))
                if value is None or value.pins or value.failed:
                    continue
                value.events = [event for event in value.events if not event.query()]
                if value.events:
                    continue
                del self.pool._versions[storage_key(self.baselines[key])]
                self.pool._resident -= value.bytes
                value.module = None
                self.pool.evictions += 1
                self.severe_evictions += 1
                self.evicted.add(key)
                evicted.append(key)
            return dict(
                severe=True,
                evicted=evicted,
                coverage_complete=not self.evicted,
                unreclaimed_bytes=max(
                    0, self.pool._resident + self.pool._reserved - target
                ),
            )

    def restore_ready(self):
        """Explicit owner-boundary recovery after background loading; no IO."""
        with self.pool._lock:
            recovered = []
            for key in sorted(self.evicted):
                value = self.pool._versions.get(storage_key(self.baselines[key]))
                if value is not None and not value.failed:
                    recovered.append(key)
            self.evicted.difference_update(recovered)
            return recovered

    def stats(self):
        with self.pool._lock:
            return dict(
                enabled=bool(self.baselines),
                required_experts=len(self.required),
                covered_experts=len(self.required) - len(self.evicted),
                missing_after_pressure=sorted(self.evicted),
                snapshot_fallbacks=self.snapshot_fallbacks,
                active_snapshots=self.active_snapshots,
                severe_evictions=self.severe_evictions,
                routed_occurrences=sum(v.count for v in self.usage.values()),
            )

    def clear(self):
        with self.pool._lock:
            if self.active_snapshots:
                raise RuntimeError(
                    "cannot clear coverage with active precision snapshots"
                )
            self.baselines.clear()
            self.required = frozenset()
            self.usage.clear()
            self.evicted.clear()


def any_key(key):
    return key.key if isinstance(key, ExpertVersion) else key
