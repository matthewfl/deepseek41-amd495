"""Real external compact/native mixed cache; explicit unqualified precision trial."""

import json
from pathlib import Path
import tempfile
import weakref
import time
import statistics
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_compact_gguf import MODEL
from ds41_external_base import ExternalCompactStore, RELEASE_CODEC
from ds41_expert_versions import ExpertVersion, PrecisionManifest, SnapshotExpertPool
from ds41_gpu_experts import GpuExpertPool, CachedMoE

torch.set_num_threads(32)
torch.manual_seed(4951017)


class Gate(torch.nn.Module):
    def forward(self, x, mask=None):
        ids = torch.tensor([1, 0], device=x.device).expand(x.shape[0], -1).contiguous()
        return (
            torch.tensor([0.25, 0.75], device=x.device)
            .expand(ids.shape[0], -1)
            .contiguous(),
            ids,
        )


class Shared(torch.nn.Module):
    def forward(self, x):
        return x * 0.01


checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
with tempfile.TemporaryDirectory(dir="cache") as directory:
    store = ExternalCompactStore(
        directory, release=MODEL, source_identity=checkpoint.metadata["source_identity"]
    )
    pool = GpuExpertPool(
        checkpoint,
        gpu_budget=128 << 20,
        cpu_budget=64 << 20,
        workers=2,
        sidecars=store,
        vendor_workspace=512 << 20,
    )
    try:
        with torch.inference_mode():
            pool.ops.set_linear_kernel("fp4_integer_fp8_vector")
            pool.transient_fp4.active = True
            key = ("main", 0, 1)
            source_hash = pool.canonical_source_hash(key)
            compact = store.register(key, source_hash)
            assert compact.artifact.codec == RELEASE_CODEC
            assert compact == store.register(
                key, source_hash
            ), "unstable release identity"
            before = torch.cuda.memory_allocated()
            with pool.acquire_version(compact) as lease:
                assert lease._version.module.codec == RELEASE_CODEC
            allocated = torch.cuda.memory_allocated() - before
            assert allocated == 0, allocated
            view = SnapshotExpertPool(pool)
            manifest = PrecisionManifest()
            # Explicit experimental assignment, not the quality policy.
            manifest.publish(compact, expected=ExpertVersion(key))
            view.snapshot = manifest.snapshot()
            moe = CachedMoE(Gate(), Shared(), view, family="main", layer=0, dim=5120)
            x = torch.randn(1024, 5120, device="cuda", dtype=torch.bfloat16) * 0.05
            expected = moe(x)
            pool.enable_routed_wmma()
            actual = moe(x)
            torch.cuda.synchronize()
            nmse = float(
                (actual.float() - expected.float()).square().sum()
                / expected.float().square().sum()
            )
            assert torch.isfinite(actual).all() and nmse < 1e-4, nmse
            assert pool.routed_batches == 1 and pool.stats()["pinned_versions"] == 0
            gemv = pool.routed_gemv
            pool.routed_gemv = None
            expected_decode = moe(x[:1])
            pool.routed_gemv = gemv
            actual_decode = moe(x[:1])
            torch.cuda.synchronize()
            decode_nmse = float(
                (actual_decode.float() - expected_decode.float()).square().sum()
                / expected_decode.float().square().sum()
            )
            assert (
                decode_nmse < 1e-4 and torch.isfinite(actual_decode).all()
            ), decode_nmse
            assert pool.routed_decode_batches == 1
            decode_times = {}
            for label, enabled in (("sequential", False), ("selected_fused", True)):
                pool.routed_gemv = gemv if enabled else None
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    moe(x[:1])
                    torch.cuda.synchronize()
                    samples.append(time.monotonic() - started)
                decode_times[label] = statistics.median(samples)
            pool.routed_gemv = gemv
            module_refs = [weakref.ref(v.module) for v in pool._versions.values()]
            # Bad provenance must not admit a replacement or leak an expert pin.
            from dataclasses import replace

            bad = ExpertVersion(
                key,
                replace(compact.artifact, source_sha256="0" * 64),
                compact.record_id,
            )
            try:
                pool.acquire_version(bad)
            except ValueError as error:
                assert "canonical payload hash mismatch" in str(error)
            else:
                raise AssertionError("bad source identity accepted")
            assert pool.stats()["pinned_versions"] == 0
            pool.set_budget(0, reclaim=True)
            assert pool.stats()["resident_payload_bytes"] == 0
            assert all(
                ref() is None for ref in module_refs
            ), "admission retained evicted modules"
            assert torch.isfinite(
                actual
            ).all(), "returned output lost with mapping retirement"
            result = dict(
                status="PASS",
                nmse=nmse,
                source_identity=checkpoint.metadata["source_identity"],
                canonical_native_expert_sha256=source_hash,
                release_codec=RELEASE_CODEC,
                quality_approved=False,
                external_weight_cuda_allocation_bytes=allocated,
                mapped_uploads=store.mapped_uploads,
                grouped_batches=pool.routed_batches,
                selected_decode_batches=pool.routed_decode_batches,
                decode_nmse=decode_nmse,
                decode_seconds=decode_times,
                admitted_modules_released_after_eviction=True,
                bad_canonical_hash_rejected=True,
                retired_payload_bytes=pool.stats()["resident_payload_bytes"],
                scope="one mapped real-release compact expert plus one native expert; operator/cache equivalence, not compact-vs-native quality, full-base residency or 64K TPS",
            )
            Path("records/external-base-cache-probe.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(json.dumps(result), flush=True)
    finally:
        pool.close()
        store.close()
checkpoint.close()
