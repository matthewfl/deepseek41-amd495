"""Chronological logical-selection coverage; not a GPU hit/TPS benchmark."""

import argparse
import json
from ds41_locality import validate_pilot
from ds41_retention import RequestRetention
from ds41_routes import Route

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("capture")
a = p.parse_args()
data = validate_pilot(json.load(open(a.capture)))

results = []
for case in data["cases"]:
    rows = sorted(
        (r for r in data["routes"] if r["request_hash"] == case["request_hash"]),
        key=lambda r: r["ordinal"],
    )
    prefill = [
        Route(**dict(r, experts=tuple(r["experts"])))
        for r in rows
        if r["phase"] == "prefill"
    ]
    decode = [r for r in rows if r["phase"] == "decode"]
    for gib in (8, 16, 32, 64, 96):
        policy = RequestRetention(rows_per_phase=2560)
        policy.observe(prefill)
        capacity = (gib << 30) // data["main_expert_bytes"]
        static = {v.key for v in policy.preferred(capacity)}
        hits = fixed = total = 0
        for position in sorted({r["position"] for r in decode}):
            group = [r for r in decode if r["position"] == position]
            selected = {v.key for v in policy.preferred(capacity)}
            for row in group:
                for expert in row["experts"]:
                    key = ("main", row["layer"], expert)
                    hits += key in selected
                    fixed += key in static
                    total += 1
            policy.observe(
                [Route(**dict(r, experts=tuple(r["experts"]))) for r in group]
            )
        results.append(
            dict(
                topic=case["topic"],
                budget_gib=gib,
                selections=total,
                recent_coverage=hits / total,
                frozen_prefill_coverage=fixed / total,
            )
        )
print(
    json.dumps(
        dict(
            scope="Logical expert selection coverage before observing each decode position; no physical cache, transfer latency or TPS claim",
            source_identity=data["source_identity"],
            results=results,
        ),
        indent=2,
    )
)
