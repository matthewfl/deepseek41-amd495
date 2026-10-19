"""Random resident KV/index state at long context; no model/checkpoint loading.

Reports component latency/rate, never full-model tokens/s. Compilation and tensor
preparation are separated from warm measurements. Check a few rows against the
reference equations rather than timing a full slow eager reference.
"""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_attention_kernel import sparse_attn
from ds41_official_kernels import sparse_attn as reference_attention, fp4_act_quant
from ds41_indexer_score import FusedIndexerScore
from ds41_index_topk import StableIndexTopK
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--context", type=int, default=65536)
p.add_argument("--queries", type=int, nargs="+", default=[1, 128, 1024])
p.add_argument("--repeats", type=int, default=3)
p.add_argument(
    "--report", type=Path, default=Path("records/synthetic-context-64k.json")
)
a = p.parse_args()
if (
    not 1 <= a.context <= 300000
    or not all(1 <= q <= 2048 for q in a.queries)
    or not 1 <= a.repeats <= 10
):
    p.error("bounded context/query/repeat counts required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="running",
    scope=__doc__,
    context=a.context,
    cases=[],
    weights="none",
    torch_version=torch.__version__,
    hip_version=torch.version.hip,
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


def measure(call, rows):
    started = time.monotonic()
    result = call()
    torch.cuda.synchronize()
    first = time.monotonic() - started
    gpu = []
    wall = []
    for _ in range(a.repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        torch.cuda.synchronize()
        beg = time.monotonic()
        start.record()
        result = call()
        end.record()
        end.synchronize()
        wall.append(time.monotonic() - beg)
        gpu.append(start.elapsed_time(end))
    return result, dict(
        first_call_seconds=first,
        median_gpu_ms=statistics.median(gpu),
        median_wall_ms=statistics.median(wall) * 1000,
        component_queries_per_second=rows / statistics.median(wall),
    )


try:
    with torch.inference_mode():
        score_backend = FusedIndexerScore()
        selector = StableIndexTopK()
        for rows in a.queries:
            prepared = time.monotonic()
            # Raw sliding-window bank plus compressed global keys, including new rows.
            raw = 128 + rows
            keys = a.context + rows
            kv = (
                torch.randn(1, raw + keys, 512, device="cuda", dtype=torch.bfloat16)
                * 0.1
            )
            q = torch.randn(1, rows, 64, 512, device="cuda", dtype=torch.bfloat16) * 0.1
            sink = torch.randn(64, device="cuda")
            positions = torch.arange(rows, device="cuda", dtype=torch.int32).reshape(
                1, rows, 1
            )
            window = positions + torch.arange(
                128, device="cuda", dtype=torch.int32
            ).reshape(1, 1, 128)
            random = torch.rand(1, rows, 512, device="cuda")
            selected = (random * (a.context + positions + 1)).int() + raw
            ids = torch.cat((window, selected), dim=-1).contiguous()
            iq = (
                torch.randn(1, rows, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            )
            ik = torch.randn(1, keys, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            iw = torch.randn(1, rows, 32, device="cuda", dtype=torch.bfloat16) * 0.1
            fp4_act_quant(iq, 32, True)
            fp4_act_quant(ik, 32, True)
            torch.cuda.synchronize()
            case = dict(
                queries=rows,
                kv_rows=raw + keys,
                selected_attention_keys=640,
                preparation_seconds=time.monotonic() - prepared,
                kv_bytes=kv.numel() * kv.element_size(),
                index_key_bytes=ik.numel() * ik.element_size(),
            )
            output, case["attention"] = measure(
                lambda: sparse_attn(q, kv, sink, ids, 512**-0.5), rows
            )
            sample = min(3, rows)
            expected = reference_attention(
                q[:, :sample], kv, sink, ids[:, :sample], 512**-0.5
            )
            error = output[:, :sample].float() - expected.float()
            case["attention_reference_sample_rows"] = sample
            case["attention_sample_nmse"] = float(
                error.square().sum() / expected.float().square().sum().clamp_min(1e-30)
            )
            assert case["attention_sample_nmse"] < 1e-4
            del output, expected, error

            # Bound score allocation to128queries even for a1024-query late-prefill tile.
            def score_and_select():
                selected = []
                for first in range(0, rows, 128):
                    end = min(rows, first + 128)
                    scores = score_backend(
                        iq[:, first:end].contiguous(),
                        ik,
                        iw[:, first:end].contiguous(),
                        first=a.context + first,
                        ratio=1,
                    )
                    selected.append(selector(scores, min(512, keys)))
                return torch.cat(selected, dim=1)

            output, case["index_score_and_topk"] = measure(score_and_select, rows)
            with vendor_math():
                ref = torch.einsum("bshd,btd->bsht", iq[:, :1], ik)
            ref = (ref.relu() * iw[:, :1].unsqueeze(-1)).sum(2)
            ref[..., a.context + 1 :] = -torch.inf
            reference_ids = (
                ref.argsort(dim=-1, descending=True, stable=True)[..., : min(512, keys)]
                .sort(-1)
                .values
            )
            case["index_sample_selected_slots_different"] = int(
                (output[:, :1] != reference_ids).sum()
            )
            case["index_reference_sample_rows"] = 1
            case["memory_allocated_bytes"] = torch.cuda.memory_allocated()
            report["cases"].append(case)
            save()
            print(json.dumps(case), flush=True)
            del (
                kv,
                q,
                sink,
                ids,
                window,
                random,
                selected,
                positions,
                iq,
                ik,
                iw,
                output,
                ref,
                reference_ids,
            )
        report["status"] = "pass"
        report["index_backend"] = score_backend.stats()
        report["selector"] = selector.stats()
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
