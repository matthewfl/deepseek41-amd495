"""Real FP2/FP4 coexistence, async promotion and frozen transaction views."""

import argparse
import json
from pathlib import Path
import tempfile
import threading
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import GpuExpertPool
from ds41_quantization_service import QuantizationService
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_transitions import VersionTransitions

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
checkpoint = NativeCheckpoint(a.catalog)
pool = service = transitions = None
native_bytes, low_bytes = 18800640, 11059200
key = ("main", 0, 0)


def wait(job):
    deadline = time.monotonic() + 20
    while not job.future.done():
        assert time.monotonic() < deadline, "transition preparation timeout"
        time.sleep(0.002)


try:
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "cache"
    ) as root:
        service = QuantizationService(checkpoint, root)
        artifact = service.request(key).result(30)
        native = ExpertVersion(key)
        compact = ExpertVersion(key, artifact.key, artifact.record_id)
        pool = GpuExpertPool(
            checkpoint, gpu_budget=native_bytes + low_bytes, sidecars=service.store
        )
        manifest = PrecisionManifest()
        transitions = VersionTransitions(pool, manifest)
        x = torch.ones((1, 5120), device="cuda", dtype=torch.bfloat16)
        route = torch.full((1, 1), 1.5, device="cuda", dtype=torch.float32)
        with pool.acquire_version(native) as lease:
            reference_native = lease.execute(x, route).cpu()
        frozen_native = manifest.snapshot()
        job = transitions.stage(compact)
        wait(job)
        assert (
            manifest.snapshot().version(key) == native
        ), "load completion changed precision"
        assert transitions.poll()[0]["status"] == "published"
        frozen_low = manifest.snapshot()
        with pool.acquire_version(compact) as lease:
            reference_low = lease.execute(x, route).cpu()
        pool.set_budget(low_bytes)
        assert pool.stats()["resident_payload_bytes"] == low_bytes
        # Transition requires both old and new, not just the target footprint.
        denied = transitions.stage(native)
        wait(denied)
        denied_result = transitions.poll()
        assert denied_result[0]["status"] == "failed", denied_result
        assert manifest.snapshot().version(key) == compact
        assert pool.stats()["reserved_payload_bytes"] == 0
        pool.set_budget(native_bytes + low_bytes)
        entered, proceed = threading.Event(), threading.Event()
        original = pool.cpu.request

        def gated(value):
            if value == key:
                entered.set()
                assert proceed.wait(10), "promotion load gate timeout"
            return original(value)

        pool.cpu.request = gated
        job = transitions.stage(native)
        assert entered.wait(10)
        during_loading = pool.stats()
        assert during_loading["resident_payload_bytes"] == low_bytes
        assert during_loading["reserved_payload_bytes"] == native_bytes
        for _ in range(3):
            with pool.acquire_version(frozen_low.version(key)) as lease:
                assert torch.equal(lease.execute(x, route).cpu(), reference_low)
        assert manifest.snapshot().version(key) == compact
        proceed.set()
        wait(job)
        pool.cpu.request = original
        assert manifest.snapshot().version(key) == compact
        assert transitions.poll()[0]["status"] == "published"
        assert manifest.snapshot().version(key) == native
        assert (
            frozen_low.version(key) == compact and frozen_native.version(key) == native
        )
        with pool.acquire_version(manifest.snapshot().version(key)) as lease:
            assert torch.equal(lease.execute(x, route).cpu(), reference_native)
        # A frozen logical version survives physical GPU eviction and reload.
        pool.set_budget(native_bytes)
        assert pool.stats()["compact_versions"] == 0
        pool.set_budget(native_bytes + low_bytes)
        with pool.acquire_version(frozen_low.version(key)) as lease:
            assert torch.equal(lease.execute(x, route).cpu(), reference_low)
        cancelled = transitions.stage(compact)
        wait(cancelled)
        cancelled_results = transitions.pause()
        assert cancelled_results[0]["status"] == "cancelled"
        assert manifest.snapshot().version(key) == native
        transitions.pause(reason="pressure")
        transitions.resume(reason="pressure")
        assert transitions.paused, "pressure recovery overrode manual pause"
        transitions.resume()
        assert not transitions.paused
        loads_before = pool.stats()["loads"]
        assert transitions.stage(compact, expected=compact) is None
        assert not transitions.pending
        assert pool.stats()["loads"] == loads_before
        # A quality report can expire after staging but before publication.
        expiry = time.monotonic() + 0.25
        expired = transitions.stage(compact, expected=native, deadline=expiry + 60)
        assert transitions.stage(compact, expected=native, deadline=expiry) is expired
        assert (
            transitions.stage(compact, expected=native, deadline=expiry + 120)
            is expired
        )
        assert expired.deadline == expiry
        wait(expired)
        time.sleep(max(0, expiry - time.monotonic()) + 0.002)
        expired_results = transitions.poll()
        assert expired_results[0]["status"] == "expired", expired_results
        assert manifest.snapshot().version(key) == native
        assert pool.stats()["pinned_versions"] == 0
        transition_stats = transitions.stats()
        assert transition_stats["pending"] == 0 and transition_stats["published"] == 2
        assert transition_stats["cancelled"] == 2 and transition_stats["failed"] == 1
        transitions.close()
        transitions = None
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        pool.set_budget(0, reclaim=True)
        released = before - torch.cuda.memory_allocated()
        assert released >= native_bytes + low_bytes
        assert pool.stats()["versions"] == 0
        print(
            json.dumps(
                dict(
                    status="PASS",
                    source_identity=checkpoint.metadata["source_identity"],
                    native_payload_bytes=native_bytes,
                    compact_payload_bytes=low_bytes,
                    loading_snapshot=during_loading,
                    denied_transition=denied_result,
                    frozen_native_epoch=frozen_native.epoch,
                    frozen_low_epoch=frozen_low.epoch,
                    final_epoch=manifest.snapshot().epoch,
                    fp2_execution_during_blocked_fp4_load_exact=True,
                    fp4_after_publication_exact=True,
                    frozen_fp2_reload_after_eviction_exact=True,
                    cancelled_ready_transition=cancelled_results,
                    expired_ready_transition=expired_results,
                    transition_stats=transition_stats,
                    stale_expected_version_skipped_without_load=True,
                    torch_active_bytes_released=released,
                    final_pool=pool.stats(),
                    scope="Real single-expert cross-tier residency, background promotion and immutable manifests; not adaptive full-model quality, MTP rollback or TPS acceptance",
                ),
                indent=2,
            )
        )
finally:
    if transitions is not None:
        transitions.close()
    if pool is not None:
        pool.close()
    if service is not None:
        service.close()
    checkpoint.close()
