"""Synthetic 64K index/attention/output chain; no checkpoint or model TPS claim.

Includes selection, sparse attention and both output projections. Excludes query
projections, RoPE, cache updates, HC, experts and all checkpoint/disk behavior.
"""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_checkpoint import NativeLinear
from ds41_dense import GroupedOutputProjection
from ds41_grouped_decode import GroupedDecode
from ds41_attention_kernel import sparse_attn
from ds41_indexer_score import FusedIndexerScore
from ds41_index_topk import StableIndexTopK
from ds41_official_kernels import fp4_act_quant

torch.set_num_threads(32)
torch.manual_seed(4951017)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--graph-native", action="store_true")
parser.add_argument(
    "--report", type=Path, default=Path("records/attention-output-chain.json")
)
args = parser.parse_args()
path = args.report
report = dict(status="running", scope=__doc__, context=65536, cases=[])


def save():
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def timing(call):
    gpu, wall = [], []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        began = time.monotonic()
        start.record()
        result = call()
        end.record()
        end.synchronize()
        gpu.append(start.elapsed_time(end))
        wall.append((time.monotonic() - began) * 1000)
    return result, dict(gpu_ms=statistics.median(gpu), wall_ms=statistics.median(wall))


save()
backend = None
execution_stream = torch.cuda.Stream()
try:
    # Build stream-owned score/cache objects on the same nondefault stream used
    # for capture and eager comparisons. Capture must not bypass ownership guards.
    with torch.inference_mode(), torch.cuda.stream(execution_stream):
        prepared = time.monotonic()
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")

        def linear(n, k):
            weight = (torch.randn(n, k, device="cuda") * 0.2).to(torch.float8_e4m3fn)
            scales = torch.full(
                (n // 32, k // 32), 120, device="cuda", dtype=torch.uint8
            )
            return NativeLinear(weight, scales, 8, ops, "synthetic")

        grouped = GroupedOutputProjection(linear(8192, 4096), 8)
        output_projection = linear(5120, 8192)
        backend = GroupedDecode(128 << 20, ops=ops, mode="autotune")
        score = FusedIndexerScore()
        selector = StableIndexTopK()
        kv = (
            torch.randn(1, 65536 + 16 + 128, 512, device="cuda", dtype=torch.bfloat16)
            * 0.1
        )
        ik = torch.randn(1, 65536 + 16, 128, device="cuda", dtype=torch.bfloat16) * 0.1
        fp4_act_quant(ik, 32, True)
        sink = torch.zeros(64, device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        report["preparation_seconds"] = time.monotonic() - prepared
        for rows in (1, 5):
            q = torch.randn(1, rows, 64, 512, device="cuda", dtype=torch.bfloat16) * 0.1
            iq = (
                torch.randn(1, rows, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            )
            iw = torch.randn(1, rows, 32, device="cuda", dtype=torch.bfloat16) * 0.1
            fp4_act_quant(iq, 32, True)
            window = torch.arange(128, device="cuda", dtype=torch.int32).view(1, 1, 128)
            window = window.expand(1, rows, 128).contiguous()

            def chain():
                scores = score(iq, ik, iw, first=65536, ratio=1)
                ids = selector(scores, 512).to(torch.int32) + 128
                ids = torch.cat((window, ids), dim=-1).contiguous()
                attended = sparse_attn(q, kv, sink, ids, 512**-0.5)
                projected = grouped(attended.reshape(1, rows, 8, 4096))
                return output_projection(projected.reshape(1, rows, 8192))

            grouped.decode_executor = None
            expected = chain()
            torch.cuda.synchronize()
            grouped.decode_executor = backend
            began = time.monotonic()
            actual = chain()
            torch.cuda.synchronize()
            first = time.monotonic() - began
            nmse = float(
                (actual.float() - expected.float()).square().sum()
                / expected.float().square().sum().clamp_min(1e-30)
            )
            assert torch.isfinite(actual).all() and nmse < 1e-5, nmse
            # Interleave paths to reduce bias from clocks/temperature.
            measurements = {"native": [], "autotuned": []}
            for mode in ("native", "autotuned", "autotuned", "native"):
                grouped.decode_executor = None if mode == "native" else backend
                _, measured = timing(chain)
                measurements[mode].append(measured)
            case = dict(
                rows=rows,
                nmse=nmse,
                first_autotuned_seconds=first,
                measurements=measurements,
            )
            for mode, values in measurements.items():
                case[mode] = {
                    key: statistics.median(v[key] for v in values)
                    for key in ("gpu_ms", "wall_ms")
                }
            case["wall_speedup"] = (
                case["native"]["wall_ms"] / case["autotuned"]["wall_ms"]
            )
            if args.graph_native:
                grouped.decode_executor = None
                reference = chain()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                began = time.monotonic()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    graph_output = chain()
                torch.cuda.synchronize()
                capture_seconds = time.monotonic() - began

                def replay():
                    graph.replay()
                    # Retain independent result lifetime, as the runtime would
                    # need to do before the next replay overwrites graph output.
                    return graph_output.clone()

                actual, measured = timing(replay)
                assert torch.equal(actual, reference)
                case["graph_native"] = dict(
                    **measured,
                    capture_seconds=capture_seconds,
                    speedup_over_native=case["native"]["wall_ms"] / measured["wall_ms"],
                    original_input_exact=True,
                )
                # Replay must consume changed GPU inputs rather than freezing
                # attention/query values or silently returning a captured result.
                q.neg_()
                iq.neg_()
                iw.neg_()
                changed_reference = chain()
                changed_actual = replay()
                torch.cuda.synchronize()
                assert torch.equal(changed_actual, changed_reference)
                assert not torch.equal(changed_reference, reference)
                case["graph_native"]["changed_input_exact"] = True
                case["graph_native"]["output_storage_independent"] = (
                    changed_actual.data_ptr() != graph_output.data_ptr()
                )
                assert case["graph_native"]["output_storage_independent"]
                del graph, graph_output
            report["cases"].append(case)
            save()
            print(json.dumps(case), flush=True)
        report["backend"] = backend.stats()
        backend.close()
        backend = None
        report["status"] = "component_pass"
        report["model_quality_approved"] = False
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
finally:
    if backend is not None:
        with torch.cuda.stream(execution_stream):
            backend.close()
