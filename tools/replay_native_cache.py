"""CPU logical route replay through real eviction code; no measured IO or TPS."""

import argparse
from collections import OrderedDict, Counter
from itertools import groupby
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from ds41_gpu_experts import GpuExpertPool, _Version
from ds41_retention import RequestRetention
from ds41_locality import validate_pilot
from ds41_routes import Route

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--capture", type=Path, required=True)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
x = validate_pilot(json.loads(a.capture.read_text()))
size = x["main_expert_bytes"]
results = []
for case in x["cases"]:
    rows = [
        Route(**{**v, "experts": tuple(v["experts"])})
        for v in x["routes"]
        if v["request_hash"] == case["request_hash"]
    ]
    rows.sort(key=lambda r: r.ordinal)
    pre = [r for r in rows if r.phase == "prefill"]
    dec = [r for r in rows if r.phase == "decode"]
    for gib in (32, 64, 96, 120, 140):
        for retain in (False, True):
            pool = GpuExpertPool.__new__(GpuExpertPool)
            pool._versions = OrderedDict()
            pool._preferred_versions = set()
            pool._resident = pool._reserved = pool.evictions = 0
            pool.budget = gib << 30
            policy = RequestRetention()
            misses = Counter()

            def access(layer, experts, phase):
                keys = [("main", layer, e) for e in sorted(set(experts))]
                for key in keys:
                    if key not in pool._versions:
                        pool._trim(size)
                        assert pool._resident + size <= pool.budget
                        pool._versions[key] = _Version(object(), size, 0)
                        pool._resident += size
                        misses[phase] += 1
                    pool._versions[key].pins += 1
                    pool._versions.move_to_end(key)
                for key in keys:
                    pool._versions[key].pins -= 1

            # Model executes a bulk routed layer's unique references, then
            # publishes accepted retention at the forward boundary.
            for layer, group in groupby(
                sorted(pre, key=lambda r: r.layer), lambda r: r.layer
            ):
                access(layer, [e for r in group for e in r.experts], "prefill")
            policy.observe(pre)
            if retain:
                pool._preferred_versions = {
                    v.key for v in policy.preferred(pool.budget // size)
                }
            by_position = []
            for position, group in groupby(dec, lambda r: r.position):
                batch = list(group)
                assert len(batch) == 40 and len({r.layer for r in batch}) == 40
                before = misses["decode"]
                for row in batch:
                    access(row.layer, row.experts, "decode")
                by_position.append(misses["decode"] - before)
                policy.observe(batch)
                if retain:
                    pool._preferred_versions = {
                        v.key for v in policy.preferred(pool.budget // size)
                    }
            n = len(by_position)
            results.append(
                dict(
                    topic=case["topic"],
                    budget_gib=gib,
                    retention=retain,
                    decode_positions=n,
                    decode_misses=misses["decode"],
                    decode_misses_per_position=by_position,
                    mean_decode_payload_bytes=(
                        misses["decode"] * size / n if n else None
                    ),
                    prefill_misses=misses["prefill"],
                    resident_payload_bytes=pool._resident,
                )
            )
report = dict(
    status="PASS",
    scope=__doc__,
    limitations="Accepted logical routes only; native uniform sizes; serial layer groups; no provisional MTP, prefetch, events, CPU/OS cache or latency; short old reference-kernel captures, not representative 64K routes or physical cache hit measurements.",
    capture_sha256=hashlib.sha256(a.capture.read_bytes()).hexdigest(),
    source_identity=x["source_identity"],
    expert_payload_bytes=size,
    results=results,
)
a.report.write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        [
            {k: v for k, v in r.items() if k not in ("decode_misses_per_position",)}
            for r in results
        ]
    ),
    flush=True,
)
