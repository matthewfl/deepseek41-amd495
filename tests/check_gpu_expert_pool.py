"""Actual exact expert residency, pins, in-flight eviction and GPU release."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import GpuExpertPool

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", type=Path, required=True)
p.add_argument("--probe", type=Path, required=True)
a = p.parse_args()
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    subprocess.run(
        [str(a.probe.resolve()), str(a.catalog.resolve()), str(root)],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )

    def fixture(name):
        return torch.frombuffer(
            bytearray((root / name).read_bytes()), dtype=torch.bfloat16
        ).clone()

    x = fixture("input.bf16").reshape(1, 5120).cuda()
    routing = torch.tensor([[1.5]], device="cuda", dtype=torch.float32)
    expected = fixture("output-2.bf16")
    checkpoint = NativeCheckpoint(a.catalog)
    size = 18800640
    pool = GpuExpertPool(checkpoint, gpu_budget=size, cpu_budget=2 * size, workers=2)
    pool.prefetch([("main", 0, 0), ("main", 0, 1)])
    lease = pool.acquire(("main", 0, 0))
    assert pool.stats()["resident_payload_bytes"] == size
    assert pool.stats()["reserved_payload_bytes"] == 0
    try:
        pool.acquire(("main", 0, 1))
    except MemoryError:
        pass
    else:
        raise AssertionError("pinned GPU budget was exceeded")
    output = lease.execute(x, routing)
    assert torch.equal(
        output.cpu().flatten().view(torch.int16), expected.view(torch.int16)
    )
    # Make a genuine GPU event remain pending without a fake timing/sleep flag.
    # Fixed out= buffers keep background work allocation bounded (~32 MiB).
    matrix = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    scratch = torch.empty_like(matrix)
    torch.mm(matrix, matrix, out=scratch)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(512):
            torch.mm(matrix, matrix, out=scratch)
        inflight_output = lease.execute(x, routing)
    lease.close()
    pending = pool.stats()["inflight_events"]
    assert pending >= 1, "queued GPU work finished before event test"
    pool.set_budget(0, reclaim=False)
    assert pool.stats()["resident_payload_bytes"] == size
    assert pool.stats()["pinned_versions"] == 0
    assert pool.stats()["over_budget_bytes"] == size
    # Restore enough space for one version. This acquisition must wait for
    # the confirmed-live event before replacing the old expert.
    pool.set_budget(size, reclaim=False)
    replacement = pool.acquire(("main", 0, 1), wait_for_inflight=True)
    stream.synchronize()
    assert torch.equal(
        inflight_output.cpu().flatten().view(torch.int16), expected.view(torch.int16)
    )
    hit = pool.acquire(("main", 0, 1))
    zero = hit.execute(x, torch.zeros_like(routing))
    assert (zero.cpu().float() == 0).all()
    hit.close()
    replacement.close()
    torch.cuda.synchronize()
    assert pool.stats()["loads"] == 2 and pool.stats()["hits"] == 1
    before_alloc = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    pool.set_budget(0, reclaim=True)
    after_alloc = torch.cuda.memory_allocated()
    after_reserved = torch.cuda.memory_reserved()
    assert pool.stats()["resident_payload_bytes"] == 0 and pool.stats()["versions"] == 0
    assert before_alloc - after_alloc >= size, (before_alloc, after_alloc)
    result = {
        "status": "PASS",
        "source_identity": checkpoint.metadata["source_identity"],
        "reference_outputs_exact": 10240,
        "zero_route_outputs_exact": 5120,
        "waited_for_inflight_replacement": True,
        "gpu_budget_bytes": size,
        "pinned_budget_rejected_second_expert": True,
        "real_pending_gpu_events": pending,
        "payload_held_until_completion": True,
        "resident_payload_after_trim": 0,
        "torch_allocated_bytes_released": before_alloc - after_alloc,
        "torch_reserved_bytes_released": before_reserved - after_reserved,
        "pool_stats": pool.stats(),
        "scope": "Real native experts, cache prefetch/upload, lease/event eviction and PyTorch allocator reclamation; not full-model serving, mixed tiers or TPS",
    }
    pool.close()
    checkpoint.close()
    print(json.dumps(result, indent=2))
