"""Routed FFN occupancy with a bounded random weight pool.

32 resident experts and5462tokens/top6 approximate1024routes per expert, as in
65536tokens/top6 over384experts. This is a component experiment, not model TPS,
full working-set IO or quality. Source packed precision and BF16 compute remain
unchanged between tile choices. Small token counts test decode/verification
occupancy instead; they do not represent the prefill workload described above.
No checkpoint weights are loaded.
"""

import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_routed_workspace import routed_ffn_workspace

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--bits", type=int, choices=(2, 4), default=2)
p.add_argument("--experts", type=int, default=32)
p.add_argument("--tokens", type=int, default=5462)
p.add_argument("--repeats", type=int, default=3)
p.add_argument(
    "--tiles", type=int, nargs="+", choices=(64, 128, 256), default=(128, 64)
)
p.add_argument("--decoders", nargs="+", choices=("scalar", "pair"), default=("scalar",))
p.add_argument(
    "--chunk-tokens",
    type=int,
    nargs="+",
    default=(0,),
    help="0 runs the full input; positive values compare sliced FFN batches",
)
p.add_argument("--compare-gemv", action="store_true")
p.add_argument("--compare-batched-gemv", action="store_true")
p.add_argument("--report", type=Path, default=Path("records/synthetic-moe.json"))
a = p.parse_args()
if not 6 <= a.experts <= 64 or not 1 <= a.tokens <= 32768 or not 1 <= a.repeats <= 10:
    p.error("bounded expert/token/repeat counts required")
if any(chunk < 0 or chunk > 32768 for chunk in a.chunk_tokens):
    p.error("chunk tokens must be0..32768")
if a.compare_batched_gemv and not a.compare_gemv:
    p.error("batched GEMV comparison requires sequential GEMV")
if a.compare_gemv and a.tokens > 5:
    p.error("sequential GEMV screen is limited to1..5tokens")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="preparing",
    scope=__doc__,
    bits=a.bits,
    experts=a.experts,
    tokens=a.tokens,
    topk=6,
    expected_routes_per_expert=a.tokens * 6 / a.experts,
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    with torch.inference_mode():
        begun = time.monotonic()
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        matrices = {name: [] for name in ("w1", "w3", "w2")}
        scales = {name: [] for name in matrices}
        for expert in range(a.experts):
            for name, n, k in (
                ("w1", 2304, 5120),
                ("w3", 2304, 5120),
                ("w2", 5120, 2304),
            ):
                if a.bits == 2:
                    w = torch.randint(
                        0, 256, (n, k // 32, 10), dtype=torch.uint8, device="cuda"
                    )
                    w[..., 8:] = 0x24
                    s = None
                else:
                    w = torch.randint(
                        0, 256, (n, k // 2), dtype=torch.uint8, device="cuda"
                    )
                    s = torch.full((n, k // 32), 124, dtype=torch.uint8, device="cuda")
                matrices[name].append(w)
                scales[name].append(s)
        x = torch.randn(a.tokens, 5120, dtype=torch.bfloat16, device="cuda") * 0.1
        indices = torch.rand(a.tokens, a.experts, device="cuda").topk(6, dim=-1).indices
        routing = torch.rand(a.tokens, 6, device="cuda")
        routing = routing / routing.sum(-1, keepdim=True) * 1.5
        shared = torch.randn_like(x) * 0.01
        torch.cuda.synchronize()
        report["preparation_seconds"] = time.monotonic() - begun
        report["weight_bytes"] = sum(
            w.numel() for group in matrices.values() for w in group
        ) + sum(s.numel() for group in scales.values() for s in group if s is not None)
        save()
        expected = None
        for decoder in a.decoders:
            for tile in a.tiles:
                backend = RoutedWmma(ops=ops, route_tile=tile, fp4_decode=decoder)
                projections = tuple(
                    backend.register(matrices[name], scales[name], bits=a.bits)
                    for name in ("w1", "w3", "w2")
                )

                for chunk_size in a.chunk_tokens:
                    chunk = min(a.tokens, chunk_size or a.tokens)

                    def call():
                        if chunk == a.tokens:
                            return backend.ffn(
                                *projections, x, indices, routing, shared=shared
                            )
                        return torch.cat(
                            [
                                backend.ffn(
                                    *projections,
                                    x[first : first + chunk].contiguous(),
                                    indices[first : first + chunk].contiguous(),
                                    routing[first : first + chunk].contiguous(),
                                    shared=shared[first : first + chunk].contiguous()
                                )
                                for first in range(0, a.tokens, chunk)
                            ],
                            dim=0,
                        )

                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    initial_allocated = torch.cuda.memory_allocated()
                    started = time.monotonic()
                    output = call()
                    torch.cuda.synchronize()
                    first = time.monotonic() - started
                    peak_delta = torch.cuda.max_memory_allocated() - initial_allocated
                    reservation = routed_ffn_workspace(
                        chunk, 5120, 2304, 6, context_rows=a.tokens
                    )
                    assert peak_delta <= reservation, (peak_delta, reservation)
                    if expected is None:
                        expected = output.clone()
                    assert torch.equal(
                        output, expected
                    ), "route tile changed tested BF16 outputs"
                    gpu = []
                    wall = []
                    for _ in range(a.repeats):
                        start, end = torch.cuda.Event(
                            enable_timing=True
                        ), torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize()
                        started = time.monotonic()
                        start.record()
                        output = call()
                        end.record()
                        end.synchronize()
                        wall.append(time.monotonic() - started)
                        gpu.append(start.elapsed_time(end))
                    ops_count = a.tokens * 6 * 3 * 5120 * 2304 * 2
                    case = dict(
                        route_tile=tile,
                        fp4_decode=decoder,
                        chunk_tokens=chunk,
                        chunk_calls=(a.tokens + chunk - 1) // chunk,
                        first_call_torch_peak_delta_bytes=peak_delta,
                        planned_workspace_bytes=reservation,
                        memory_scope="Torch allocated delta; excludes weights/source tensors and driver/compiler allocations; shared matmul excluded",
                        first_call_seconds=first,
                        median_gpu_ms=statistics.median(gpu),
                        median_wall_ms=statistics.median(wall) * 1000,
                        output_exact=True,
                        bf16_matmul_flops=ops_count,
                        effective_bf16_tflops=ops_count
                        / (statistics.median(gpu) * 1e9),
                        scope="FFN region includes quantization/routes/combination; excludes shared expert matmul and setup; no NPU contribution",
                    )
                    report["cases"].append(case)
                    save()
                    print(json.dumps(case), flush=True)
        if a.compare_gemv:
            from ds41_routed_gemv import RoutedGemv

            backend = RoutedWmma(ops=ops)
            gemv = RoutedGemv(backend)
            rows = []
            route_ids = []
            for row in range(a.tokens):
                selected, order = indices[row].sort()
                ids = selected.cpu().tolist()
                route_ids.extend(ids)
                projections = tuple(
                    backend.register(
                        [matrices[name][expert] for expert in ids],
                        [scales[name][expert] for expert in ids],
                        bits=a.bits,
                    )
                    for name in ("w1", "w3", "w2")
                )
                rows.append((projections, routing[row].gather(0, order).contiguous()))

            def sequential_gemv():
                return torch.cat(
                    [
                        gemv.ffn(
                            (projections,),
                            x[row : row + 1],
                            weights,
                            shared_fn=lambda row=row: shared[row : row + 1],
                        )
                        for row, (projections, weights) in enumerate(rows)
                    ],
                    dim=0,
                )

            began = time.monotonic()
            actual = sequential_gemv()
            torch.cuda.synchronize()
            first = time.monotonic() - began
            error = float(
                (actual.float() - expected.float()).square().sum()
                / expected.float().square().sum().clamp_min(1e-30)
            )
            assert torch.isfinite(actual).all() and error < 1e-6, error
            gpu, wall = [], []
            for _ in range(a.repeats):
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                began = time.monotonic()
                start.record()
                sequential_gemv()
                end.record()
                end.synchronize()
                gpu.append(start.elapsed_time(end))
                wall.append((time.monotonic() - began) * 1000)
            report["sequential_gemv"] = dict(
                first_call_seconds=first,
                median_gpu_ms=statistics.median(gpu),
                median_wall_ms=statistics.median(wall),
                wmma_nmse=error,
                scope="existing fused GEMV called per token; precomputed descriptors/route sorting and shared matmul excluded; no chunk kernel implemented",
            )
            print(json.dumps(report["sequential_gemv"]), flush=True)
            if a.compare_batched_gemv:
                projections = tuple(
                    backend.register(
                        [matrices[name][expert] for expert in route_ids],
                        [scales[name][expert] for expert in route_ids],
                        bits=a.bits,
                    )
                    for name in ("w1", "w3", "w2")
                )
                sorted_routing = torch.stack([weights for _, weights in rows])

                def batched_gemv():
                    return gemv.ffn_rows(
                        (projections,), x, sorted_routing, shared_fn=lambda: shared
                    )

                candidate = batched_gemv()
                torch.cuda.synchronize()
                assert torch.equal(
                    candidate, actual
                ), "batched GEMV changed sequential outputs"
                gpu, wall = [], []
                for _ in range(a.repeats):
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    began = time.monotonic()
                    start.record()
                    candidate = batched_gemv()
                    end.record()
                    end.synchronize()
                    gpu.append(start.elapsed_time(end))
                    wall.append((time.monotonic() - began) * 1000)
                report["batched_gemv"] = dict(
                    median_gpu_ms=statistics.median(gpu),
                    median_wall_ms=statistics.median(wall),
                    sequential_exact=True,
                    sequential_speedup=report["sequential_gemv"]["median_wall_ms"]
                    / statistics.median(wall),
                    scope="route-major fused GEMV; descriptors/sorting precomputed, shared matmul excluded; not serving performance",
                )
                print(json.dumps(report["batched_gemv"]), flush=True)

        report["status"] = "pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
