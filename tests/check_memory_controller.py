"""Injected pressure on real expert allocations, without loading the model."""

import argparse
from dataclasses import asdict
import json
from types import SimpleNamespace
import torch
from ds41_checkpoint import NativeCheckpoint, NativeLinear, DiskEngramEmbedding
from ds41_engram_prefetch import EngramPrefetch
from ds41_native import NativeOps
from ds41_vendor import DenseVendorCache
from ds41_dense import GroupedOutputProjection
from ds41_grouped_decode import GroupedDecode
from ds41_gpu_experts import GpuExpertPool
from ds41_memory_controller import MemoryController, MemoryPressureError
from ds41_pressure import BudgetPolicy, LinuxMemory, MemorySample
from ds41_samples import SampleBank
from ds41_sample_transactions import SampleTransactions

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
checkpoint = NativeCheckpoint(a.catalog)
size = 18800640
pool = GpuExpertPool(checkpoint, gpu_budget=3 * size, vendor_workspace=32 << 20)
held = []
dense_cache = DenseVendorCache(96 * 128 * 2)
grouped_cache = GroupedDecode(96 * 128 * 2, mode="bmm")
engram_prefetch = None
engram_disk = None


class Probe:
    def sample(self, **gpu):
        return MemorySample(available=1 << 30, **gpu)


try:
    for expert in range(3):
        lease = pool.acquire(("main", 0, expert))
        if expert < 2:
            held.append(lease)
        else:
            lease.close()
    dense = NativeLinear(
        torch.ones((96, 128), device="cuda").to(torch.float8_e4m3fn),
        torch.full((3, 4), 127, device="cuda", dtype=torch.uint8),
        8,
        NativeOps(),
        "synthetic-pressure",
    )
    dense_input = torch.ones((5, 128), device="cuda", dtype=torch.bfloat16)
    assert dense_cache.linear(dense, dense_input) is not None
    grouped_projection = GroupedOutputProjection(dense, 3)
    grouped_input = torch.ones((1, 1, 3, 128), device="cuda", dtype=torch.bfloat16)
    assert grouped_cache(grouped_projection, grouped_input) is not None
    assert grouped_cache.weights.resident > 0

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    pool.prefetch([("main", 0, 3)])

    class TransitionObserver:
        pauses = 0

        def pause(self, *, reason="manual"):
            self.pauses += 1

        def resume(self, *, reason="manual"):
            pass

    transition_observer = TransitionObserver()
    sample_bank = SampleBank(sample_every=1)
    sample_bank.offer(
        ("main", 0, 0), "request", 0, 0, 32, lambda: (b"\0" * 64, 1.0), phase="prefill"
    )
    assert sample_bank.stats()["retained"] == 1
    staged = SampleTransactions(sample_bank)
    staged.begin("verification", "request")
    stage = staged.observer("verification")
    stage.offer(
        ("main", 0, 1),
        "request",
        0,
        0,
        32,
        lambda: (b"\1" * 64, 1.0),
        phase="decode",
        _selected=True,
    )
    assert staged.stats()["charged_bytes"] > 0

    class Hash(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layout = SimpleNamespace(layer_ids=(1,))

        def forward(self, ids):
            return ids[:, :, None, None]

    hash_module = Hash()
    engram_disk = DiskEngramEmbedding(
        checkpoint,
        "layers.1.engram.embed",
        workers=2,
        batched_rows=True,
        max_indices=4096,
    )
    engram_prefetch = EngramPrefetch(
        hash_module, {1: engram_disk}, budget=2 << 20, min_tokens=1
    )
    runtime = SimpleNamespace(
        pool=pool,
        device=torch.cuda.current_device(),
        _contexts=SimpleNamespace(bytes_per_context=5472768),
        precision_transitions=transition_observer,
        sample_bank=sample_bank,
        sample_transactions=staged,
        dense_vendor=dense_cache,
        grouped_decode=grouped_cache,
        engram_prefetch=engram_prefetch,
    )
    policy = BudgetPolicy(ceiling=3 * size, floor=size)
    controller = MemoryController(runtime, policy=policy, probe=Probe())
    pressured = controller.tick(force=True)
    after = torch.cuda.memory_allocated()
    after_reserved = torch.cuda.memory_reserved()
    assert pressured["pool"]["resident_payload_bytes"] == 2 * size
    assert pressured["pool"]["over_budget_bytes"] == size
    assert pressured["pool"]["pinned_versions"] == 2
    assert after <= before - size, (before, after)
    assert sample_bank.paused and sample_bank.stats()["charged_bytes"] == 0
    assert staged.stats()["charged_bytes"] == 0
    assert staged.stats()["transactions"] == 1
    assert transition_observer.pauses >= 1
    assert not pressured["engram_prefetch"]["allow_admission"]
    assert not pressured["pool"]["prefetch_enabled"]
    assert not pressured["expert_vendor"]["allow_admission"]
    assert pressured["dense_vendor"]["resident_payload_bytes"] == 0
    assert not pressured["dense_vendor"]["allow_admission"]
    assert pressured["grouped_decode"]["derived_weights"]["resident_payload_bytes"] == 0
    assert not pressured["grouped_decode"]["derived_weights"]["allow_admission"]
    assert pressured["pool"]["prefetch_slots"] == 0
    try:
        controller.admit()
    except MemoryPressureError as exc:
        assert exc.status_code == 503
    else:
        raise AssertionError("pressure admitted new request")
    x = torch.ones((1, 5120), device="cuda", dtype=torch.bfloat16)
    route = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    assert torch.isfinite(held[0].execute(x, route)).all()
    for lease in held:
        lease.close()
    held.clear()
    torch.cuda.synchronize()
    retired = controller.tick(force=True)
    assert retired["pool"]["resident_payload_bytes"] == size
    assert retired["pool"]["over_budget_bytes"] == 0
    # Exact demand loading remains operational while prefetch is disabled.
    with pool.acquire(("main", 0, 3), wait_for_inflight=True) as lease:
        assert torch.isfinite(lease.execute(x, route)).all()

    class IoProbe:
        def sample(self, **gpu):
            return MemorySample(available=1 << 40, io_some_avg10=20, **gpu)

    controller.probe = IoProbe()
    controller.policy.last_pressure = None
    io_only = controller.tick(force=True)
    assert io_only["decision"]["reason"] == "io_pressure"
    assert not io_only["decision"]["allow_background"]
    assert not io_only["engram_prefetch"]["allow_admission"]
    assert not sample_bank.paused, "IO-only stalls suppressed non-IO input capture"
    assert pool.prefetch_enabled
    assert pool.prefetch_window == min(2, pool.prefetch_limit)
    pool.prefetch([("main", 0, expert) for expert in range(10, 15)])
    assert 0 < pool.stats()["prefetch_slots"] <= 2
    assert io_only["dense_vendor"][
        "allow_admission"
    ], "IO-only stalls disabled foreground GEMM"
    assert dense_cache.linear(dense, dense_input) is not None
    assert io_only["grouped_decode"]["derived_weights"]["allow_admission"]
    assert grouped_cache(grouped_projection, grouped_input) is not None

    class QuietProbe:
        def sample(self, **gpu):
            return MemorySample(available=1 << 40, **gpu)

    controller.probe = QuietProbe()
    quiet = controller.tick(force=True)
    assert quiet["decision"]["allow_background"]
    assert pool.prefetch_window == pool.prefetch_limit
    pool.prefetch([("main", 0, expert) for expert in range(10, 15)])
    assert pool.stats()["prefetch_slots"] == 5
    pool.set_prefetch_enabled(True, limit=2)
    assert pool.stats()["prefetch_slots"] == 2
    pool.set_prefetch_enabled(True)
    assert pool.prefetch_window == pool.prefetch_limit
    for limit in (0, pool.prefetch_limit + 1):
        try:
            pool.set_prefetch_enabled(True, limit=limit)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid prefetch window accepted")

    assert engram_prefetch.allow_admission
    with engram_prefetch.scope(0, 64):
        ids = torch.arange(64, device="cuda").reshape(1, -1)
        hashes = hash_module(ids)
        controller.probe = IoProbe()
        active_io = controller.tick(force=True)
        assert not engram_prefetch.allow_admission
        # Pausing optional future IO must not invalidate current required rows.
        value = engram_disk(hashes[:, :, 0, :])
        assert torch.isfinite(value).all()
    assert engram_prefetch.stats()["active_charge_bytes"] == 0
    controller.probe = QuietProbe()
    controller.tick(force=True)

    class BrokenProbe:
        def sample(self, **gpu):
            raise OSError("injected telemetry read error")

    sample_bank.resume(reason="pressure")
    stage.offer(
        ("main", 0, 1),
        "request",
        1,
        0,
        32,
        lambda: (b"\2" * 64, 1.0),
        phase="decode",
        _selected=True,
    )
    assert staged.stats()["charged_bytes"] > 0
    controller.probe = BrokenProbe()
    dense_cache.set_admission(True)
    assert dense_cache.linear(dense, dense_input) is not None
    missing = controller.tick(force=True)
    assert missing["dense_vendor"]["resident_payload_bytes"] == 0
    assert not missing["dense_vendor"]["allow_admission"]
    assert missing["grouped_decode"]["derived_weights"]["resident_payload_bytes"] == 0
    assert not missing["grouped_decode"]["derived_weights"]["allow_admission"]
    assert not missing["decision"]["allow_admission"]
    assert missing["decision"]["reason"] == "telemetry_unavailable"
    assert missing["sample"] is None
    assert not missing["engram_prefetch"]["allow_admission"]
    assert staged.stats()["charged_bytes"] == 0
    assert staged.stats()["transactions"] == 1
    assert not missing["expert_vendor"]["allow_admission"]
    live = asdict(LinuxMemory().sample())
    print(
        json.dumps(
            dict(
                status="PASS",
                expert_bytes=size,
                pressure_snapshot=pressured,
                retired_snapshot=retired,
                torch_active_bytes_released=before - after,
                torch_reserved_bytes_released=before_reserved - after_reserved,
                pinned_expert_execution_finite=True,
                demand_load_with_prefetch_disabled=True,
                live_linux_sample=live,
                missing_telemetry_snapshot=missing,
                transition_pause_calls=transition_observer.pauses,
                sample_transactions=staged.stats(),
                engram_prefetch_pressure_pause_and_active_consume=True,
                io_only_capture_allowed=True,
                io_only_foreground_dense_allowed=True,
                io_only_prefetch_window=2,
                prefetch_shrink_and_restore_checked=True,
                io_only_snapshot=io_only,
                scope="Injected memory pressure with real native expert allocations; no whole-model/KV/MTP/quantization or OS-level available-memory claim",
            ),
            indent=2,
        )
    )
finally:
    if engram_prefetch is not None:
        engram_prefetch.close()
    if engram_disk is not None:
        engram_disk.close()
    for lease in held:
        lease.close()
    pool.close()
    grouped_cache.close()
    dense_cache.close()
    checkpoint.close()
