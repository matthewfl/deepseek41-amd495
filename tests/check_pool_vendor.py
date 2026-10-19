"""Transient projection attached to real leased experts: fidelity and eviction."""

import argparse
import gc
import json
import weakref
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import GpuExpertPool

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--case", required=True)
p.add_argument("--grouped", action="store_true")
a = p.parse_args()
data = torch.load(a.case, map_location="cpu", weights_only=True)
checkpoint = NativeCheckpoint(a.catalog)
pool = GpuExpertPool(
    checkpoint,
    gpu_budget=40 << 20,
    vendor_workspace=(128 if a.grouped else 32) << 20,
    vendor_grouped=a.grouped,
)
try:
    assert checkpoint.metadata["source_identity"] == data["source_identity"]
    capture = data["captures"][0]
    ids, counts = capture["indices"].flatten().unique(return_counts=True)
    expert = int(ids[counts.argmax()])
    row, slot = torch.where(capture["indices"] == expert)
    x = capture["x"][row].cuda()
    routing = capture["weights"][row, slot, None].cuda()
    executor = pool.transient_fp4
    assert not executor.active
    with pool.acquire(("main", data["layer"], expert)) as lease:
        module = weakref.ref(lease._version.module)
        expected = lease.execute(x, routing)
        with executor.scope(True):
            actual = lease.execute(x, routing)
            calls = executor.calls
            lease.execute(x[:1].contiguous(), routing[:1].contiguous())
            assert executor.calls == calls
        assert not executor.active
        try:
            with executor.scope(True):
                raise RuntimeError("scope failure")
        except RuntimeError:
            pass
        assert not executor.active
    torch.cuda.synchronize()
    error = actual.float() - expected.float()
    nmse = float(error.square().sum() / expected.float().square().sum())
    assert nmse < 0.001 and executor.calls == 3
    if a.grouped:
        assert torch.equal(actual, expected), "captured grouped expert differs"
    pool.set_budget(0, reclaim=True)
    gc.collect()
    assert module() is None, "transient executor retained evicted expert"
    assert pool.stats()["resident_payload_bytes"] == 0
    print(
        json.dumps(
            dict(
                status="PASS",
                nmse=nmse,
                rows=x.shape[0],
                source_module_evicted=True,
                decode_native=True,
                scope_restored=True,
                executor=executor.stats(),
                pool=pool.stats(),
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    pool.close()
    checkpoint.close()
