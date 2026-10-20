"""Actual native expert pool: streamed chunk replay and partial-load retirement.

Eight resident-format experts only, no model/KV load or throughput claim.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_expert_versions import ExpertVersion
from ds41_gpu_experts import GpuExpertPool

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--baseline-source", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
spec = importlib.util.spec_from_file_location(
    "ds41_stream_pool_oracle", a.baseline_source
)
oracle = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = oracle
spec.loader.exec_module(oracle)
torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
pool = None
report = dict(status="setup", scope=__doc__)


def create(cls=GpuExpertPool, budget=512 << 20, stream=2):
    result = cls(checkpoint, gpu_budget=budget, workers=4, prefetch_limit=8)
    options = dict(stream_groups=stream) if cls is GpuExpertPool else {}
    result.enable_routed_wmma(chunk_rows=64, fp4_decode="pair", **options)
    return result


try:
    with torch.inference_mode():
        x = torch.randn(129, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
        indices = torch.rand(129, 8, device="cuda").topk(6, -1).indices
        weights = torch.rand(129, 6, device="cuda").softmax(-1) * 1.5
        refs = tuple(ExpertVersion(("main", 0, e)) for e in range(8))
        shared = lambda part: torch.zeros_like(part)
        pool = create(oracle.GpuExpertPool)
        expected = pool.execute_routed_versions(refs, x, indices, weights, shared)
        torch.cuda.synchronize()
        pool.enable_routed_wmma(
            chunk_rows=64, fp4_decode="pair", small_batches=True, small_gemv=True
        )
        small_expected = {}
        for rows in (1, 5):
            keys = sorted(indices[:rows].flatten().unique().cpu().tolist())
            chosen = tuple(refs[e] for e in keys)
            small_expected[rows] = pool.execute_routed_versions(
                chosen,
                x[:rows],
                indices[:rows].contiguous(),
                weights[:rows].contiguous(),
                shared,
            )
        torch.cuda.synchronize()
        pool.close()
        pool = create()
        actual = pool.execute_routed_versions(refs, x, indices, weights, shared)
        torch.cuda.synchronize()
        assert torch.equal(actual, expected), "streamed first chunk/tail changed output"
        assert pool.routed_chunks == 3 and pool.routed_streamed_batches == 1
        stats = pool.stats()
        assert stats["pinned_versions"] == stats["reserved_payload_bytes"] == 0
        warm = pool.execute_routed_versions(refs, x, indices, weights, shared)
        torch.cuda.synchronize()
        assert torch.equal(warm, expected) and pool.routed_streamed_batches == 1
        report["chunk_replay"] = dict(
            exact=True,
            chunk_rows=64,
            rows=129,
            tail_rows=1,
            hot_path_exact=True,
            hot_path_not_streamed=True,
            leases_retired=True,
        )
        pool.enable_routed_wmma(
            chunk_rows=64,
            fp4_decode="pair",
            small_batches=True,
            small_gemv=True,
            stream_groups=2,
        )
        for rows, reference in small_expected.items():
            keys = sorted(indices[:rows].flatten().unique().cpu().tolist())
            chosen = tuple(refs[e] for e in keys)
            result = pool.execute_routed_versions(
                chosen,
                x[:rows],
                indices[:rows].contiguous(),
                weights[:rows].contiguous(),
                shared,
            )
            torch.cuda.synchronize()
            assert torch.equal(result, reference), (
                rows,
                "descriptor refactor changed GEMV",
            )
            assert pool.routed_streamed_batches == 1
        report["decode_regression"] = dict(
            single_and_five_position_exact=True, streaming_not_used=True
        )
        pool.close()
        pool = create()
        original = pool.acquire_version
        captured = []
        called = []

        def fail_after_first_group(ref, **kwargs):
            if len(captured) == 2:
                assert (
                    pool.routed_wmma.calls >= 2
                ), "failure occurred before gate/up submission"
                raise MemoryError("injected demand load failure")
            lease = original(ref, **kwargs)
            captured.append(lease._version)
            return lease

        pool.acquire_version = fail_after_first_group

        def callback(part):
            called.append(True)
            return torch.zeros_like(part)

        try:
            pool.execute_routed_versions(refs, x, indices, weights, callback)
        except MemoryError as error:
            assert str(error) == "injected demand load failure"
        else:
            raise AssertionError("partial submission silently fell back")
        assert not called
        assert len(captured) == 2 and all(v.pins == 0 and v.events for v in captured)
        torch.cuda.synchronize()
        assert all(all(e.query() for e in v.events) for v in captured)
        assert pool.stats()["reserved_payload_bytes"] == 0
        pool.set_budget(0)
        assert pool.stats()["resident_payload_bytes"] == 0
        report["partial_failure"] = dict(
            propagated=True,
            no_shared_callback=True,
            completion_events_recorded=True,
            pins_released=True,
            drained_reclaim=True,
        )
        captured.clear()
        pool.close()
        pool = create(budget=1 << 20)
        result = pool.execute_routed_versions(refs, x, indices, weights, callback)
        assert result is None and pool.loads == 0 and not called
        report["admission"] = dict(undersized_budget_declined_before_load=True)
        report.update(
            status="pass", source_identity=checkpoint.metadata["source_identity"]
        )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    if pool is not None:
        pool.close()
    checkpoint.close()
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
