"""Small source expert IO/compute overlap screen; no full model load."""

import json
import time
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import GpuExpertPool

torch.set_num_threads(32)
torch.manual_seed(4950422)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
keys = [("main", 0, i) for i in range(8)]
x = torch.randn((1, 5120), device="cuda", dtype=torch.bfloat16)
routing = torch.ones((1, 1), device="cuda", dtype=torch.float32)
reference = None


def read_bytes():
    values = dict(
        line.split(":", 1) for line in Path("/proc/self/io").read_text().splitlines()
    )
    return int(values["read_bytes"])


def run(window):
    global reference
    pool = GpuExpertPool(checkpoint, gpu_budget=3 * 18800640, cpu_budget=64 << 20)
    try:
        pool.set_native_linear_kernel("fp4_integer")
        pool.set_prefetch_enabled(bool(window), limit=window or None)
        torch.cuda.synchronize()
        before = read_bytes()
        start = time.monotonic()
        outputs = []
        peak = 0
        for i, key in enumerate(keys):
            pool.prefetch(keys[i : i + pool.prefetch_limit])
            peak = max(peak, pool.stats()["prefetch_slots"])
            with pool.acquire(key, wait_for_inflight=True) as lease:
                outputs.append(lease.execute(x, routing))
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        disk_bytes = read_bytes() - before
        actual = torch.cat(outputs).cpu()
        if reference is None:
            reference = actual
        assert torch.equal(actual, reference), "lookahead changed expert outputs"
        assert torch.isfinite(actual).all()
        stats = pool.stats()
        assert stats["loads"] == len(keys)
        assert peak <= window
        assert stats["pinned_versions"] == 0
        return dict(
            window=window,
            seconds=elapsed,
            physical_read_bytes=disk_bytes,
            peak_prefetch_slots=peak,
            outputs_exact=True,
            pool=stats,
        )
    finally:
        pool.close()


try:
    # Exclude initialization and prewarm both variants' checkpoint pages. This
    # does not drop the OS page cache or measure cold physical NVMe throughput.
    warmups = [run(0), run(2)]
    records = [run(window) for window in (0, 2, 2, 0)]
    old = sum(r["seconds"] for r in records if r["window"] == 0)
    new = sum(r["seconds"] for r in records if r["window"] == 2)
    print(
        json.dumps(
            dict(
                status="PASS",
                source_identity=checkpoint.metadata["source_identity"],
                records=records,
                warmups=warmups,
                wall_speedup=old / new,
                scope="Eight actual source experts, single-row full FFNs, fresh logical CPU/GPU caches per run, warm OS pages, A/B/B/A. Not cold NVMe bandwidth or model TPS.",
            ),
            indent=2,
        )
    )
finally:
    checkpoint.close()
