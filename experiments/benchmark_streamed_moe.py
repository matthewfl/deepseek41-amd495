"""One real native expert layer, random routed inputs: cold/warm dispatch.

No model/core/KV load. Omits router, shared expert, attention and Engram. Measures
actual cache/read/upload/registration/FFN path, not full-model TPS or quality.
"""

import argparse
import json
from pathlib import Path
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import GpuExpertPool
from ds41_expert_versions import ExpertVersion

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=65536)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--prefetch", type=int, default=8)
p.add_argument("--layer", type=int, default=0)
p.add_argument("--chunk-rows", type=int, default=32768)
p.add_argument("--report", type=Path, default=Path("records/streamed-moe.json"))
a = p.parse_args()
if not (
    1 <= a.tokens <= 65536
    and 1 <= a.workers <= 32
    and 1 <= a.prefetch <= 32
    and 0 <= a.layer < 40
    and 32 <= a.chunk_rows <= 32768
):
    p.error("invalid bounded geometry/workers")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="starting",
    scope=__doc__,
    tokens=a.tokens,
    workers=a.workers,
    prefetch=a.prefetch,
    layer=a.layer,
    chunk_rows=a.chunk_rows,
    cases=[],
)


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


save()
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
pool = None
try:
    with torch.inference_mode():
        pool = GpuExpertPool(
            checkpoint,
            gpu_budget=8 << 30,
            workers=a.workers,
            prefetch_limit=a.prefetch,
        )
        pool.enable_routed_wmma(chunk_rows=a.chunk_rows, fp4_decode="pair")
        report["source_identity"] = checkpoint.metadata["source_identity"]
        x = torch.randn(a.tokens, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
        indices = torch.rand(a.tokens, 384, device="cuda").topk(6, dim=-1).indices
        weights = (
            torch.rand(a.tokens, 6, device="cuda", dtype=torch.float32).softmax(-1)
            * 1.5
        )
        selected = indices.flatten().unique().cpu().tolist()
        references = tuple(ExpertVersion(("main", a.layer, e)) for e in selected)
        report["selected_experts"] = len(references)
        expected = None
        for label in ("cold_pool", "warm_pool"):
            torch.cuda.synchronize()
            before_io = io()
            before_wall = dict(pool.routed_wall)
            before_loads = pool.loads
            report["status"] = label
            save()
            began = time.monotonic()
            actual = pool.execute_routed_versions(
                references, x, indices, weights, lambda x: torch.zeros_like(x)
            )
            assert actual is not None
            torch.cuda.synchronize()
            seconds = time.monotonic() - began
            finite = bool(torch.isfinite(actual).all())
            assert finite
            if expected is not None:
                assert torch.equal(actual, expected), "resident replay changed output"
            else:
                expected = actual.clone()
            case = dict(
                label=label,
                seconds=seconds,
                expert_loads=pool.loads - before_loads,
                host_phase_seconds={
                    k: v - before_wall[k] for k, v in pool.routed_wall.items()
                },
                process_io_delta={k: v - before_io[k] for k, v in io().items()},
                finite=True,
                warm_replay_exact=label == "warm_pool",
            )
            report["cases"].append(case)
            save()
            print(json.dumps(case), flush=True)
        report.update(status="pass", pool=pool.stats())
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    if pool is not None:
        pool.close()
    checkpoint.close()
    save()
