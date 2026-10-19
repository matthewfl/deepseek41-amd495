"""Immutable precision manifests, separate from evictable GPU residency.

Snapshots pin version identities, not all GPU allocations. Evicted versions can
be reloaded from their immutable records without changing the transaction view.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
import operator
import threading
import time
import math
from ds41_artifacts import ArtifactKey, valid_hash


def expert_key(key):
    family, layer, expert = key
    layer, expert = operator.index(layer), operator.index(expert)
    if family not in ("main", "mtp") or min(layer, expert) < 0:
        raise ValueError("invalid expert key")
    return family, layer, expert


@dataclass(frozen=True)
class ExpertVersion:
    key: tuple
    artifact: ArtifactKey | None = None
    record_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "key", expert_key(self.key))
        if self.artifact is None:
            if self.record_id is not None:
                raise ValueError("native version has no sidecar")
        else:
            self.artifact.validate()
            if (
                self.artifact.family,
                self.artifact.layer,
                self.artifact.expert,
            ) != self.key or not valid_hash(self.record_id):
                raise ValueError("sidecar version/expert mismatch")

    @property
    def tier(self):
        return "fp4" if self.artifact is None else "fp2s"


@dataclass(frozen=True)
class PrecisionSnapshot:
    epoch: int
    versions: object

    def __post_init__(self):
        object.__setattr__(self, "versions", MappingProxyType(dict(self.versions)))

    def version(self, key):
        key = expert_key(key)
        return self.versions.get(key, ExpertVersion(key))


class PrecisionManifest:
    def __init__(self, *, clock=time.monotonic):
        self.lock = threading.RLock()
        self.clock = clock
        self.created_at = clock()
        if type(self.created_at) not in (int, float) or not math.isfinite(
            self.created_at
        ):
            raise ValueError("finite publication clock required")
        self.last_change = self.created_at
        self.changed = {}
        self.epoch = 0
        self.versions = {}

    def snapshot(self):
        with self.lock:
            return PrecisionSnapshot(self.epoch, self.versions)

    def changed_at(self, key):
        key = expert_key(key)
        with self.lock:
            return self.changed.get(key, self.created_at)

    def publish(self, version, *, expected):
        if (
            not isinstance(version, ExpertVersion)
            or not isinstance(expected, ExpertVersion)
            or version.key != expected.key
        ):
            raise ValueError("invalid version transition")
        with self.lock:
            current = self.versions.get(version.key, ExpertVersion(version.key))
            if current != expected:
                return False
            if current == version:
                return True
            changed_at = self.clock()
            if (
                type(changed_at) not in (int, float)
                or not math.isfinite(changed_at)
                or changed_at < self.last_change
            ):
                raise ValueError("publication clock moved backwards or became invalid")
            self.versions[version.key] = version
            self.changed[version.key] = self.last_change = changed_at
            self.epoch += 1
            return True

    def publish_many(self, transitions):
        """Bounded atomic CAS for startup/base assignments; one new epoch."""
        pairs = []
        keys = set()
        for version, expected in transitions:
            if (
                len(pairs) >= 32768
                or not isinstance(version, ExpertVersion)
                or not isinstance(expected, ExpertVersion)
                or version.key != expected.key
                or version.key in keys
            ):
                raise ValueError("invalid or duplicate batch precision transition")
            keys.add(version.key)
            pairs.append((version, expected))
        with self.lock:
            if any(
                self.versions.get(v.key, ExpertVersion(v.key)) != e for v, e in pairs
            ):
                return False
            changed = [v for v, e in pairs if v != e]
            if not changed:
                return True
            changed_at = self.clock()
            if (
                type(changed_at) not in (int, float)
                or not math.isfinite(changed_at)
                or changed_at < self.last_change
            ):
                raise ValueError("publication clock moved backwards or became invalid")
            for version in changed:
                self.versions[version.key] = version
                self.changed[version.key] = changed_at
            self.last_change = changed_at
            self.epoch += 1
            return True


class SnapshotExpertPool:
    """One serialized model forward uses one fixed logical precision view."""

    def __init__(self, pool):
        self.pool = pool
        self.snapshot = None
        self.observer = None
        self.routes = None
        self.route_transaction = None
        self.request_id = None
        self.start_position = 0
        self.phase_override = None

    @property
    def prefetch_limit(self):
        return self.pool.prefetch_limit

    def prefetch(self, keys):
        if self.snapshot is None:
            raise RuntimeError("expert precision snapshot not bound")
        # Native reads use the existing async cache. Compact miss prefetch will
        # be added separately; demand reload already preserves the same version.
        native = [key for key in keys if self.snapshot.version(key).artifact is None]
        self.pool.prefetch(native)

    @contextmanager
    def routed_positions(self, start, phase):
        if type(start) is not int or start < 0 or phase not in ("prefill", "decode"):
            raise ValueError("invalid route position/phase override")
        old_start, old_phase = self.start_position, self.phase_override
        self.start_position, self.phase_override = start, phase
        try:
            yield
        finally:
            self.start_position, self.phase_override = old_start, old_phase

    def record_routes(self, layer, rows):
        if self.routes is None:
            return
        if (
            self.snapshot is None
            or self.request_id is None
            or self.route_transaction is None
        ):
            raise RuntimeError("routing outside a bound forward")
        for offset, choices in enumerate(rows):
            self.routes.record(
                self.request_id,
                self.snapshot.epoch,
                self.start_position + offset,
                layer,
                choices,
                phase=self.phase_override
                or ("prefill" if self.start_position == 0 else "decode"),
                transaction=self.route_transaction,
            )

    def observe(self, key, inputs, routing, positions):
        if self.observer is None:
            return
        if self.snapshot is None or self.request_id is None:
            raise RuntimeError("sampling outside a bound request")
        from ds41_sample_capture import capture_inputs

        capture_inputs(
            self.observer,
            key,
            self.request_id,
            [self.start_position + p for p in positions],
            self.snapshot.epoch,
            inputs,
            routing,
            phase=self.phase_override
            or ("prefill" if self.start_position == 0 else "decode"),
        )

    def execute_routed(self, keys, x, indices, weights, shared_fn):
        if self.snapshot is None:
            raise RuntimeError("expert precision snapshot not bound")
        # Main model only for now; draft/MTP keeps its existing execution path.
        if any(key[0] != "main" for key in keys):
            return None
        return self.pool.execute_routed_versions(
            [self.snapshot.version(key) for key in keys],
            x,
            indices,
            weights,
            shared_fn,
        )

    def acquire(self, key, *, wait_for_inflight=False):
        if self.snapshot is None:
            raise RuntimeError("expert precision snapshot not bound")
        return self.pool.acquire_version(
            self.snapshot.version(key), wait_for_inflight=wait_for_inflight
        )
