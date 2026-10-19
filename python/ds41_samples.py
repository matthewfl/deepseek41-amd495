"""Bounded, request-separated priority reservoir of expert input bytes.

The producer is called only after metadata admission. One serialized producer
may temporarily stage one extra vector; consumers must budget their own retained
sample snapshots. Accounting is conservative payload/metadata, not a hard RSS cap.
"""

from dataclasses import dataclass
import hashlib
import heapq
import math
import threading
import time
from ds41_expert_versions import expert_key

OVERHEAD = 1024


@dataclass(frozen=True)
class ExpertSample:
    expert: tuple
    request_hash: str
    position: int
    precision_epoch: int
    phase: str
    split: str
    width: int
    values: bytes
    routing: float
    priority: int
    captured_at: float

    @property
    def charge(self):
        return len(self.values) + OVERHEAD


class SampleBank:
    def __init__(
        self, *, budget_bytes=256 << 20, per_stratum=32, sample_every=1024, seed=495
    ):
        if (
            type(budget_bytes) is not int
            or budget_bytes < OVERHEAD + 64
            or type(per_stratum) is not int
            or per_stratum < 1
            or type(sample_every) is not int
            or sample_every < 1
        ):
            raise ValueError("invalid sample retention limits")
        self.budget, self.per_stratum, self.sample_every = (
            budget_bytes,
            per_stratum,
            sample_every,
        )
        self.seed = str(seed).encode()
        self.lock = threading.RLock()
        self.slots, self.buckets, self.content = {}, {}, {}
        self.heap = []
        self.used = 0
        self.pause_reasons = set()
        self.observations = self.copied = self.accepted = self.duplicates = (
            self.errors
        ) = 0

    @property
    def paused(self):
        with self.lock:
            return bool(self.pause_reasons)

    def request_identity(self, request_id):
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError("bounded opaque request id required")
        value = hashlib.blake2b(request_id.encode(), digest_size=16).hexdigest()
        return value, "validation" if int(value[:8], 16) % 5 == 0 else "training"

    def _drop(self, identity):
        sample = self.slots.pop(identity)
        self.used -= sample.charge
        bucket = self.buckets[(sample.expert, sample.split)]
        del bucket[identity]
        if not bucket:
            del self.buckets[(sample.expert, sample.split)]
        del self.content[(sample.expert, hashlib.sha256(sample.values).digest())]

    def select_rows(self, key, request_id, position, epoch, total, *, phase):
        """Random-phase stride: marginal 1/N sampling without N row hashes."""
        key = expert_key(key)
        request_hash, _ = self.request_identity(request_id)
        if type(total) is not int or total < 0:
            raise ValueError("invalid row count")
        encoded = repr(("stride", key, request_hash, position, epoch, phase)).encode()
        offset = (
            int.from_bytes(
                hashlib.blake2b(self.seed + encoded, digest_size=8).digest(), "little"
            )
            % self.sample_every
        )
        with self.lock:
            rows = (
                range(0, 0) if self.paused else range(offset, total, self.sample_every)
            )
            self.observations += total - len(rows)
            return rows

    def offer(
        self,
        key,
        request_id,
        position,
        epoch,
        width,
        producer,
        *,
        phase,
        _selected=False
    ):
        key = expert_key(key)
        if (
            type(position) is not int
            or position < 0
            or type(epoch) is not int
            or epoch < 0
            or type(width) is not int
            or not 0 < width <= 8192
            or width % 32
            or phase not in ("prefill", "decode")
        ):
            raise ValueError("invalid expert sample metadata")
        request_hash, split = self.request_identity(request_id)
        encoded = repr((key, request_hash, position, epoch, phase)).encode()
        identifier = hashlib.blake2b(encoded, digest_size=16).digest()
        hashed = hashlib.blake2b(self.seed + encoded, digest_size=24).digest()
        priority = int.from_bytes(hashed[8:16], "little")
        charge = width * 2 + OVERHEAD
        with self.lock:
            self.observations += 1
            if (
                self.paused
                or (
                    not _selected
                    and int.from_bytes(hashed[:8], "little") % self.sample_every
                )
                or charge > self.budget
            ):
                return False
            if identifier in self.slots:
                self.duplicates += 1
                return False
            bucket = self.buckets.get((key, split), {})
            victims = {}
            if len(bucket) >= self.per_stratum:
                victim = min(bucket, key=lambda item: bucket[item].priority)
                if priority <= bucket[victim].priority:
                    return False
                victims[victim] = bucket[victim]
            needed = (
                self.used
                + charge
                - sum(v.charge for v in victims.values())
                - self.budget
            )
            if needed > 0:
                while self.heap and self.heap[0][1] not in self.slots:
                    heapq.heappop(self.heap)
                if not self.heap or priority <= self.heap[0][0]:
                    return False
                candidates = list(self.heap)
                while needed > 0 and candidates:
                    old_priority, identity = heapq.heappop(candidates)
                    if identity not in self.slots or identity in victims:
                        continue
                    if priority <= old_priority:
                        return False
                    victims[identity] = self.slots[identity]
                    needed -= self.slots[identity].charge
                if needed > 0:
                    return False
            try:
                values, routing = producer()
                self.copied += 1
                if (
                    not isinstance(values, bytes)
                    or len(values) != width * 2
                    or not math.isfinite(routing)
                    or routing < 0
                ):
                    raise ValueError("invalid BF16 sample payload/routing")
            except Exception:
                self.errors += 1
                return False
            fingerprint = (key, hashlib.sha256(values).digest())
            if fingerprint in self.content:
                self.duplicates += 1
                return False
            sample = ExpertSample(
                key,
                request_hash,
                position,
                epoch,
                phase,
                split,
                width,
                values,
                float(routing),
                priority,
                time.monotonic(),
            )
            for victim in victims:
                self._drop(victim)
            self.slots[identifier] = sample
            self.buckets.setdefault((key, split), {})[identifier] = sample
            self.content[fingerprint] = identifier
            heapq.heappush(self.heap, (priority, identifier))
            self.used += charge
            self.accepted += 1
            if len(self.heap) > 2 * len(self.slots) + 32:
                self.heap = [
                    (s.priority, identity) for identity, s in self.slots.items()
                ]
                heapq.heapify(self.heap)
            return True

    def samples(self, key, split, *, limit=64):
        key = expert_key(key)
        if (
            split not in ("training", "validation")
            or type(limit) is not int
            or not 1 <= limit <= 1024
        ):
            raise ValueError("invalid sample snapshot selection")
        with self.lock:
            rows = self.buckets.get((key, split), {}).values()
            return tuple(sorted(rows, key=lambda s: s.priority, reverse=True)[:limit])

    def pause(self, *, clear=False, reason="manual"):
        with self.lock:
            self.pause_reasons.add(reason)
            if clear:
                self.clear()

    def clear(self):
        """Release retained vectors without changing independent pause reasons."""
        with self.lock:
            self.slots.clear()
            self.buckets.clear()
            self.content.clear()
            self.heap.clear()
            self.used = 0

    def resume(self, *, reason="manual"):
        with self.lock:
            self.pause_reasons.discard(reason)

    def stats(self):
        with self.lock:
            return dict(
                budget_bytes=self.budget,
                charged_bytes=self.used,
                retained=len(self.slots),
                experts=len({key[0] for key in self.buckets}),
                training=sum(s.split == "training" for s in self.slots.values()),
                validation=sum(s.split == "validation" for s in self.slots.values()),
                observations=self.observations,
                copied=self.copied,
                accepted=self.accepted,
                duplicates=self.duplicates,
                errors=self.errors,
                paused=self.paused,
                sample_every=self.sample_every,
            )
