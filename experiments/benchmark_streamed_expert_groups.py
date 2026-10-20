"""One real expert layer: acquire-all versus lazy gate/up submission.

Random inputs, identical chunk geometry, native FP4, fresh bounded pools and
file-specific cold hints. No router/shared-expert GEMM/attention/Engram/model TPS.
The experiment drains GPU work before releasing leases, including exceptions.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_expert_versions import ExpertVersion
from ds41_gpu_experts import GpuExpertPool

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--tokens", type=int, default=32768)
p.add_argument("--experts", type=int, default=384)
p.add_argument("--group-size", type=int, default=8)
p.add_argument(
    "--integrated",
    action="store_true",
    help="exercise opt-in pool API instead of prototype iterator",
)
p.add_argument(
    "--baseline-source",
    type=Path,
    help="preserved pre-change GPU pool module for acquire-all controls",
)
a = p.parse_args()
if (
    a.report.exists()
    or not 6 <= a.experts <= 384
    or not 32 <= a.tokens <= 65536
    or not 1 <= a.group_size <= 32
):
    p.error("new report and bounded geometry required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="setup",
    scope=__doc__,
    tokens=a.tokens,
    experts=a.experts,
    group_size=a.group_size,
    integrated=a.integrated,
    cases=[],
)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
pool = None
leases = []


def io():
    return {
        k: int(v)
        for k, v in (
            line.split(":", 1)
            for line in Path("/proc/self/io").read_text().splitlines()
        )
    }


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    baseline_class = GpuExpertPool
    if a.baseline_source:
        spec = importlib.util.spec_from_file_location(
            "ds41_stream_baseline_pool", a.baseline_source
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        baseline_class = module.GpuExpertPool
        report["baseline_source"] = dict(
            path=str(a.baseline_source),
            sha256=hashlib.sha256(a.baseline_source.read_bytes()).hexdigest(),
        )
    with torch.inference_mode():
        root = Path(checkpoint.metadata["source_root"])
        report["source_identity"] = checkpoint.metadata["source_identity"]
        with sqlite3.connect(checkpoint.catalog) as db:
            ranges = [
                row[1:]
                for row in db.execute(
                    "select name,shard,offset,bytes from tensors where name like 'layers.0.ffn.experts.%'"
                )
                if int(row[0].split(".")[4]) < a.experts
            ]
        assert len(ranges) == a.experts * 6
        x = torch.randn(a.tokens, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
        indices = torch.rand(a.tokens, a.experts, device="cuda").topk(6, -1).indices
        routing = torch.rand(a.tokens, 6, device="cuda").softmax(-1) * 1.5
        selected = indices.flatten().unique().cpu().tolist()
        assert len(selected) == a.experts
        refs = tuple(ExpertVersion(("main", 0, e)) for e in selected)
        expected = None
        for mode in ("acquire_all", "streamed", "streamed", "acquire_all"):
            pool_class = baseline_class if mode == "acquire_all" else GpuExpertPool
            pool = pool_class(
                checkpoint, gpu_budget=8 << 30, workers=32, prefetch_limit=32
            )
            options = (
                dict(stream_groups=a.group_size)
                if a.integrated and mode == "streamed"
                else {}
            )
            pool.enable_routed_wmma(
                chunk_rows=min(a.tokens, 32768), fp4_decode="pair", **options
            )
            # Research-only larger workspace screen; serving admission stays capped.
            # Resident random-geometry test must pass before trying this branch.
            if a.tokens > 32768:
                pool.routed_chunk_rows = a.tokens
                report["experimental_chunk_override"] = a.tokens
            backend = pool.routed_wmma
            # Warm dynamic pointwise compilation outside each timed IO case.
            z = torch.zeros(32 * 6, 2304, device="cuda", dtype=torch.bfloat16)
            backend.activation(z, z, torch.ones(32 * 6, 1, device="cuda"), 10.0)
            backend.reduction(
                torch.zeros(32 * 6, 5120, device="cuda", dtype=torch.bfloat16),
                torch.zeros(32, 5120, device="cuda", dtype=torch.bfloat16),
                6,
            )
            del z
            torch.cuda.synchronize()
            page = os.sysconf("SC_PAGE_SIZE")
            for shard, offset, size in ranges:
                begin = offset // page * page
                end = (offset + size + page - 1) // page * page
                fd = os.open(root / shard, os.O_RDONLY | os.O_CLOEXEC)
                try:
                    os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            report.update(status="measuring", current=mode)
            save()
            before = io()
            started = time.monotonic()
            group_ready = []

            def groups():
                for first in range(0, len(refs), a.group_size):
                    batch = []
                    for offset in range(first, min(first + a.group_size, len(refs))):
                        pool.prefetch([r.key for r in refs[offset : offset + 32]])
                        lease = pool.acquire_version(
                            refs[offset], wait_for_inflight=True
                        )
                        leases.append(lease)
                        batch.append((refs[offset].key[2], lease._version.module))
                    projections = []
                    for name in ("w1", "w3", "w2"):
                        admitted = [None] * a.experts
                        for expert, module in batch:
                            linear = getattr(module, name)
                            admitted[expert] = backend.admit(
                                linear.weight, linear.scale, bits=4
                            )
                        projections.append(backend.register_admitted(admitted))
                    group_ready.append(time.monotonic() - started)
                    yield tuple(projections)

            if mode == "acquire_all" or a.integrated:
                output = pool.execute_routed_versions(
                    refs, x, indices, routing, lambda part: torch.zeros_like(part)
                )
            else:
                output = backend.ffn_stream(
                    groups(),
                    x,
                    indices,
                    routing,
                    experts=a.experts,
                    shared_fn=lambda: torch.zeros_like(x),
                )
            assert output is not None
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            delta = {k: v - before[k] for k, v in io().items()}
            assert torch.isfinite(output).all()
            if expected is None:
                expected = output.clone()
            assert torch.equal(output, expected), "loading schedule changed FFN output"
            for lease in leases:
                lease.close()
            leases.clear()
            cold_stats = pool.stats()
            assert (
                cold_stats["pinned_versions"] == 0
                and cold_stats["reserved_payload_bytes"] == 0
            )
            warm_check = None
            if a.integrated:
                streamed = getattr(pool, "routed_streamed_batches", 0)
                assert streamed == (1 if mode == "streamed" else 0)
                loads = pool.loads
                warm_output = pool.execute_routed_versions(
                    refs, x, indices, routing, lambda part: torch.zeros_like(part)
                )
                torch.cuda.synchronize()
                assert torch.equal(warm_output, expected)
                assert pool.loads == loads
                assert getattr(pool, "routed_streamed_batches", 0) == streamed
                warm_check = dict(exact=True, no_loads=True, hot_path_not_streamed=True)
                del warm_output
            case = dict(
                mode=mode,
                seconds=elapsed,
                expert_loads=pool.loads,
                output_exact=True,
                process_io_delta=delta,
                group_ready_seconds=group_ready,
                host_phases=cold_stats["routed_host_wall_seconds"],
                warm_check=warm_check,
            )
            report["cases"].append(case)
            save()
            print(json.dumps(case), flush=True)
            del output
            pool.close()
            pool = None
        report["status"] = "pass"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    if pool is not None:
        # Positive-path fixture only: a fatal drain error must not close/free
        # submitted expert leases as though completion had been established.
        torch.cuda.synchronize()
        for lease in leases:
            lease.close()
        pool.close()
    checkpoint.close()
    save()
