"""Bounded request-local retention scores from accepted immutable Route rows.

Scores balance requests and phases rather than letting a long prefill dominate.
This selects soft cache hints only; precision publication remains independent.
"""

from collections import Counter, deque
from ds41_expert_versions import ExpertVersion
from ds41_routes import Route


class RequestRetention:
    def __init__(self, *, max_requests=32, rows_per_layer=64, min_per_layer=1):
        if any(type(v) is not int or v < 1 for v in (max_requests, rows_per_layer)):
            raise ValueError("positive retention bounds required")
        self.max_requests = max_requests
        self.rows_per_layer = rows_per_layer
        if type(min_per_layer) is not int or not 0 <= min_per_layer <= 384:
            raise ValueError("per-layer preference floor must be 0..384")
        self.min_per_layer = min_per_layer
        self.requests = {}
        self.last_ordinal = -1

    def observe(self, rows):
        # Validate whole batch before mutation; caller owns policy serialization.
        rows = tuple(rows)
        ordinal = self.last_ordinal
        new_requests = set(self.requests)
        for row in rows:
            if not isinstance(row, Route) or row.ordinal <= ordinal:
                raise ValueError("ordered accepted Route rows required")
            if (
                row.phase not in ("prefill", "decode")
                or not 0 <= row.layer < 40
                or not 1 <= len(row.experts) <= 6
                or len(set(row.experts)) != len(row.experts)
                or any(type(e) is not int or not 0 <= e < 384 for e in row.experts)
            ):
                raise ValueError("invalid route phase")
            ordinal = row.ordinal
            new_requests.add(row.request_hash)
        if len(new_requests) > self.max_requests:
            raise OverflowError("active retention request capacity exhausted")
        for row in rows:
            phases = self.requests.setdefault(row.request_hash, {})
            layers = phases.setdefault(row.phase, {})
            window = layers.setdefault(row.layer, deque(maxlen=self.rows_per_layer))
            window.append(row)
        self.last_ordinal = ordinal

    def release(self, request_hash):
        self.requests.pop(request_hash, None)

    def scores(self):
        """Accepted request/phase-balanced usage, keyed by (layer, expert)."""
        scores = Counter()
        for phases in self.requests.values():
            for layers in phases.values():
                counts = Counter(
                    (r.layer, e)
                    for window in layers.values()
                    for r in window
                    for e in r.experts
                )
                total = sum(counts.values())
                for key, count in counts.items():
                    scores[key] += count / (total * len(phases))
        return scores

    def preferred(self, capacity):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("nonnegative expert capacity required")
        scores = self.scores()
        ranked = [key for key, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
        selected = []
        chosen = set()
        per_layer = Counter()
        # Reserve preference slots one round at a time before global filling.
        # If capacity is below the observed layer count, stronger layer winners
        # take priority. These remain soft hints, never GPU allocation pins.
        for floor in range(self.min_per_layer):
            for key in ranked:
                if len(selected) == capacity:
                    break
                if key not in chosen and per_layer[key[0]] == floor:
                    selected.append(key)
                    chosen.add(key)
                    per_layer[key[0]] += 1
        for key in ranked:
            if len(selected) == capacity:
                break
            if key not in chosen:
                selected.append(key)
                chosen.add(key)
        return [ExpertVersion(("main", layer, expert)) for layer, expert in selected]

    def stats(self):
        return dict(
            active_requests=len(self.requests),
            retained_rows=sum(
                len(window)
                for phases in self.requests.values()
                for layers in phases.values()
                for window in layers.values()
            ),
            max_requests=self.max_requests,
            rows_per_layer=self.rows_per_layer,
            min_per_layer=self.min_per_layer,
            last_accepted_ordinal=self.last_ordinal,
        )
