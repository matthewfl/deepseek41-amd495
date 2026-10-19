"""Real-source grouped FFN cache integration; not a full-model benchmark."""

import json
import argparse
from pathlib import Path
import statistics
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_expert_versions import PrecisionManifest, SnapshotExpertPool
from ds41_gpu_experts import GpuExpertPool, CachedMoE

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--small-batches", action="store_true")
a = p.parse_args()

torch.set_num_threads(32)
torch.manual_seed(4951017)


class Gate(torch.nn.Module):
    def forward(self, x, mask=None):
        ids = torch.tensor([0, 1], device=x.device).expand(x.shape[0], -1)
        return torch.full(ids.shape, 0.5, device=x.device), ids


class Shared(torch.nn.Module):
    def forward(self, x):
        return x * 0.01


checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
pool = GpuExpertPool(
    checkpoint,
    gpu_budget=128 << 20,
    cpu_budget=64 << 20,
    workers=2,
    vendor_workspace=512 << 20,
)
pool.ops.set_linear_kernel("fp4_integer_fp8_vector")
pool.transient_fp4.active = True
view = SnapshotExpertPool(pool)
view.snapshot = PrecisionManifest().snapshot()
moe = CachedMoE(Gate(), Shared(), view, family="main", layer=0, dim=5120)
try:
    with torch.inference_mode():
        x = (
            torch.randn(
                5 if a.small_batches else 1024,
                5120,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        expected = moe(x)
        pool.enable_routed_wmma(small_batches=a.small_batches)
        actual = moe(x)
        torch.cuda.synchronize()
        nmse = float(
            (actual.float() - expected.float()).square().sum()
            / expected.float().square().sum()
        )
        assert torch.isfinite(actual).all() and nmse < 1e-4, nmse
        assert pool.routed_batches == 1
        assert pool.stats()["pinned_versions"] == 0
        assert all(v.events for v in pool._versions.values())
        assert (
            len({id(v.events[-1]) for v in pool._versions.values()}) == 1
        ), "shared event missing"
        times = {}
        backend = pool.routed_wmma
        for label, enabled in [("reference", False), ("grouped", True)]:
            pool.routed_wmma = backend if enabled else None
            samples = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                moe(x)
                torch.cuda.synchronize()
                samples.append(time.monotonic() - start)
            times[label] = statistics.median(samples)
        pool.routed_wmma = backend
        # Cross multiple small chunk boundaries using the same retained leases.
        pool.routed_chunk_rows = 257
        chunked = moe(x)
        torch.cuda.synchronize()
        chunk_nmse = float(
            (chunked.float() - actual.float()).square().sum()
            / actual.float().square().sum()
        )
        assert chunk_nmse < 1e-4, chunk_nmse
        pool.routed_chunk_rows = 8192
        original = backend.ffn_groups

        def submitted_failure(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected post-submission failure")

        backend.ffn_groups = submitted_failure
        try:
            try:
                moe(x)
            except RuntimeError as error:
                assert str(error) == "injected post-submission failure"
            else:
                raise AssertionError("submitted failure was swallowed")
        finally:
            backend.ffn_groups = original
        assert pool.stats()["pinned_versions"] == 0
        assert len({id(v.events[-1]) for v in pool._versions.values()}) == 1
        torch.cuda.synchronize()
        pool.set_budget(18800640, reclaim=True)
        before = pool.routed_batches
        fallback = moe(x)
        torch.cuda.synchronize()
        assert pool.routed_batches == before, "insufficient-budget batch submitted"
        assert torch.equal(expected, fallback), "fallback changed numerics"
        assert pool.stats()["pinned_versions"] == 0
        pool.set_budget(0, reclaim=True)
        assert pool.stats()["resident_payload_bytes"] == 0
        record = dict(
            status="PASS",
            tokens=x.shape[0],
            nmse=nmse,
            seconds=times,
            speedup=times["reference"] / times["grouped"],
            shared_completion_event=True,
            post_submission_failure_releases_pins=True,
            chunk_boundary_nmse=chunk_nmse,
            insufficient_budget_fallback_exact=True,
            retired_payload_bytes=pool.stats()["resident_payload_bytes"],
            scope="two real native experts, synthetic input at the reported token count, shared branch, snapshot/cache leases and pressure fallback; no model/64K throughput claim",
        )
        Path(
            "records/routed-cache-small.json"
            if a.small_batches
            else "records/routed-cache-probe.json"
        ).write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
finally:
    pool.close()
    checkpoint.close()
