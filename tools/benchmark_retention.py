"""Paired native expert-cache benchmark with fixed teacher-forced tokens."""

import argparse
import json
from pathlib import Path
import time
import torch
from ds41_model import TargetRuntime
from ds41_routes import RouteJournal
from ds41_retention import RequestRetention
from ds41_quality import distribution_metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--capture", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--budget-gib", type=int, default=8)
p.add_argument("--decode", type=int, default=16)
a = p.parse_args()
if not 1 <= a.decode <= 32 or not 1 <= a.budget_gib <= 96:
    p.error("decode must be 1..32, budget 1..96 GiB")
data = json.loads(a.capture.read_text())
assert data["status"] == "COMPLETE"
case = next(c for c in data["cases"] if c["topic"] == "code")
teacher = case["output_token_ids"][: a.decode]
assert len(teacher) == a.decode
journal = RouteJournal(per_layer=256, max_pending=10240)
r = TargetRuntime(
    a.catalog, max_context=128, expert_budget=a.budget_gib << 30, route_journal=journal
)
runs = []
reference = None


def save(status):
    record = dict(
        status=status,
        source_identity=r.checkpoint.metadata["source_identity"],
        budget_bytes=a.budget_gib << 30,
        input_tokens=len(case["input_token_ids"]),
        decode_inputs=a.decode,
        runs=runs,
        scope="One teacher-forced code continuation, native reference kernels, no MTP; route tracing enabled in both modes; device-complete wall times; cold GPU/CPU expert caches but OS page cache uncontrolled; not representative serving qualification",
    )
    temporary = a.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(a.output)


try:
    assert data["source_identity"] == r.checkpoint.metadata["source_identity"]
    for enabled in (False, True, True, False):
        r.reset()
        r.route_journal = RouteJournal(per_layer=256, max_pending=10240)
        r.route_journal.bind_source(r.checkpoint.metadata["source_identity"])
        r.retention_policy = RequestRetention() if enabled else None
        r.pool.set_preferred_versions([])
        torch.cuda.synchronize()
        r.pool.set_budget(0, reclaim=True)
        r.pool.cpu.set_budget(0)
        assert r.pool.stats()["resident_payload_bytes"] == 0
        r.pool.set_budget(a.budget_gib << 30)
        r.pool.cpu.set_budget(256 << 20)
        before = r.pool.stats().copy()
        scores, times, loads = [], [], []
        values = [case["input_token_ids"]] + [[t] for t in teacher]
        for ids in values:
            value = torch.tensor([ids], device="cuda")
            count = r.pool.stats()["loads"]
            torch.cuda.synchronize()
            start = time.monotonic()
            _, score, _ = r.forward(value, r.position)
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
            loads.append(r.pool.stats()["loads"] - count)
            scores.append(score.cpu())
        combined = torch.cat(scores)
        if reference is None:
            reference = combined
        exact = torch.equal(reference, combined)
        runs.append(
            dict(
                retention=enabled,
                prefill_seconds=times[0],
                prefill_tps=len(values[0]) / times[0],
                decode_seconds=sum(times[1:]),
                decode_tps=a.decode / sum(times[1:]),
                prefill_loads=loads[0],
                decode_loads=sum(loads[1:]),
                decode_loads_by_step=loads[1:],
                decode_seconds_by_step=times[1:],
                identical_logits=exact,
                quality=None if exact else distribution_metrics(reference, combined),
                preferred_versions=r.pool.stats()["preferred_versions"],
                evictions=r.pool.stats()["evictions"] - before["evictions"],
            )
        )
        save("RUNNING")
        if not exact:
            raise RuntimeError("fixed native expert precision changed logits")
    save("COMPLETE")
finally:
    r.close()
