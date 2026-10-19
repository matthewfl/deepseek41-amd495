"""Bounded logical accepted-route history, independent of GPU execution.

Per-layer windows avoid letting one long layer-major prefill erase every other
layer. This is not a physical cache-access trace: provisional work is discarded
on rollback. Callers must export/measure physical loads separately.
"""

from collections import Counter, deque
from dataclasses import dataclass, asdict, replace
import hashlib
import threading


@dataclass(frozen=True)
class Route:
    request_hash: str
    epoch: int
    position: int
    layer: int
    experts: tuple
    phase: str
    ordinal: int = -1


class RouteJournal:
    def __init__(
        self,
        *,
        layers=40,
        experts=384,
        topk=6,
        per_layer=256,
        max_pending=2048,
        max_transactions=32
    ):
        if any(
            type(v) is not int
            for v in (layers, experts, topk, per_layer, max_pending, max_transactions)
        ) or not (
            1 <= layers <= 256
            and 1 <= experts <= 4096
            and 1 <= topk <= min(64, experts)
            and per_layer >= 1
            and max_pending >= layers
            and max_transactions >= 1
        ):
            raise ValueError("invalid route journal limits")
        self.layers, self.experts, self.topk = layers, experts, topk
        self.per_layer, self.max_pending, self.max_transactions = (
            per_layer,
            max_pending,
            max_transactions,
        )
        self.history = [deque() for _ in range(layers)]
        self.counts = Counter()
        self.pending = {}
        self.pending_seen = {}
        self.pending_rows = 0
        self.staging_per_layer = min(per_layer, max_pending // layers)
        self.staging_evicted = self.accepted_route_rows = self.observed = 0
        self.committed = self.discarded = self.dropped = self.evicted = 0
        self.lock = threading.RLock()
        self.source_identity = None

    def bind_source(self, identity):
        if (
            not isinstance(identity, str)
            or len(identity) != 64
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise ValueError("canonical source digest required")
        with self.lock:
            if self.source_identity is not None and self.source_identity != identity:
                raise ValueError("route journal belongs to another checkpoint")
            if self.source_identity is None and (self.committed or self.pending):
                raise ValueError("bind route source before recording")
            self.source_identity = identity

    def begin(self, transaction):
        if transaction is None:
            raise ValueError("route transaction cannot be None")
        with self.lock:
            if transaction in self.pending:
                raise ValueError("route transaction already exists")
            if len(self.pending) >= self.max_transactions:
                raise OverflowError("route transaction capacity exhausted")
            self.pending[transaction] = {}
            self.pending_seen[transaction] = 0

    def record(
        self, request, epoch, position, layer, experts, *, phase, transaction=None
    ):
        choices = tuple(experts)
        if (
            not isinstance(request, str)
            or not 1 <= len(request) <= 128
            or type(epoch) is not int
            or epoch < 0
            or type(position) is not int
            or position < 0
            or type(layer) is not int
            or not 0 <= layer < self.layers
            or len(choices) != self.topk
            or any(type(v) is not int or not 0 <= v < self.experts for v in choices)
            or len(set(choices)) != self.topk
            or phase not in ("prefill", "decode")
        ):
            raise ValueError("invalid routed token metadata")
        request_hash = hashlib.blake2b(request.encode(), digest_size=16).hexdigest()
        with self.lock:
            if transaction is not None and transaction not in self.pending:
                raise ValueError("unknown route transaction")
            route = Route(
                request_hash, epoch, position, layer, choices, phase, self.observed
            )
            self.observed += 1
            if transaction is None:
                self.accepted_route_rows += 1
                self._publish(route)
            else:
                self.pending_seen[transaction] += 1
                windows = self.pending[transaction]
                window = windows.get(layer)
                if window is not None and len(window) >= self.staging_per_layer:
                    window.popleft()
                    self.pending_rows -= 1
                    self.staging_evicted += 1
                if self.pending_rows >= self.max_pending:
                    self.dropped += 1
                    return False
                if window is None:
                    window = windows[layer] = deque()
                window.append(route)
                self.pending_rows += 1
        return True

    def _publish(self, route):
        route = replace(route, ordinal=self.committed)
        window = self.history[route.layer]
        if len(window) >= self.per_layer:
            old = window.popleft()
            for expert in old.experts:
                key = (old.layer, expert)
                self.counts[key] -= 1
                if not self.counts[key]:
                    del self.counts[key]
            self.evicted += 1
        window.append(route)
        for expert in route.experts:
            self.counts[(route.layer, expert)] += 1
        self.committed += 1

    def rollback(self, transaction):
        """Discard provisional rows; leave transaction open for valid replay."""
        with self.lock:
            windows = self.pending[transaction]
            self.discarded += self.pending_seen[transaction]
            self.pending_rows -= sum(map(len, windows.values()))
            self.pending_seen[transaction] = 0
            windows.clear()

    def commit(self, transaction):
        with self.lock:
            windows = self.pending.pop(transaction)
            rows = sorted(
                (row for window in windows.values() for row in window),
                key=lambda row: row.ordinal,
            )
            self.pending_rows -= len(rows)
            self.accepted_route_rows += self.pending_seen.pop(transaction)
            for row in rows:
                self._publish(row)

    def abort(self, transaction):
        with self.lock:
            self.rollback(transaction)
            del self.pending[transaction]
            del self.pending_seen[transaction]

    def accepted_after(self, ordinal):
        """Immutable accepted rows still retained after a publication cursor.

        Bounded journal windows may have evicted earlier rows; this does not
        promise a lossless subscriber queue. Provisional rows are never exposed.
        """
        if type(ordinal) is not int or ordinal < -1:
            raise ValueError("valid publication cursor required")
        with self.lock:
            return tuple(
                sorted(
                    (
                        row
                        for window in self.history
                        for row in window
                        if row.ordinal > ordinal
                    ),
                    key=lambda row: row.ordinal,
                )
            )

    def snapshot(self):
        """Per-layer accepted windows, no prompts, tokens or raw request IDs."""
        with self.lock:
            return [
                asdict(row)
                for row in sorted(
                    (row for window in self.history for row in window),
                    key=lambda row: row.ordinal,
                )
            ]

    def stats(self, *, hottest=16):
        if type(hottest) is not int or hottest < 0:
            raise ValueError("nonnegative hot-expert limit required")
        with self.lock:
            hot = sorted(self.counts.items(), key=lambda item: (-item[1], item[0]))[
                :hottest
            ]
            return dict(
                source_identity=self.source_identity,
                retained=sum(map(len, self.history)),
                capacity=self.layers * self.per_layer,
                pending=self.pending_rows,
                pending_capacity=self.max_pending,
                staging_per_layer=self.staging_per_layer,
                staging_evicted=self.staging_evicted,
                accepted_route_rows=self.accepted_route_rows,
                observed_route_rows=self.observed,
                provisional_route_rows=sum(self.pending_seen.values()),
                retained_by_layer=[len(window) for window in self.history],
                transactions=len(self.pending),
                committed=self.committed,
                discarded=self.discarded,
                dropped=self.dropped,
                evicted=self.evicted,
                hot=[dict(layer=k[0], expert=k[1], selections=v) for k, v in hot],
                scope="logical accepted routes in per-layer windows; not physical cache traffic",
            )
