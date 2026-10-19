"""Bounded four-expert packed-WMMA versus vendor BMM FFN opportunity screen.

Random original FP4/E8 weights, native activation quantization and identical
SwiGLU/routing. Contiguous one-route inputs isolate expert compute; this is not
arbitrary top6 dispatch, expert IO, model quality or model TPS. Expanded weights
are derived BF16 compute buffers, not a change to checkpoint quantization.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--rows", type=int, nargs="+", default=(128, 512, 1024))
p.add_argument("--matmul", choices=("bmm", "loop"), default="bmm")
p.add_argument("--blas", choices=("default", "cublas", "cublaslt"), default="default")
p.add_argument(
    "--compile",
    action="store_true",
    help="autotune project with Inductor ATEN/TRITON candidates",
)
p.add_argument(
    "--profile",
    action="store_true",
    help="capture separate untimed traces and kernel aggregates",
)
p.add_argument(
    "--gemm-backends", choices=("ATEN,TRITON", "TRITON"), default="ATEN,TRITON"
)
a = p.parse_args()
if a.report.exists() or any(not 1 <= r <= 2048 for r in a.rows):
    p.error("new report and1..2048rows required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
if a.blas != "default":
    torch.backends.cuda.preferred_blas_library(a.blas)
report = dict(
    status="setup",
    scope=__doc__,
    experts=4,
    matmul=a.matmul,
    requested_blas=a.blas,
    selected_blas=str(torch.backends.cuda.preferred_blas_library()),
    compiled_project=a.compile,
    gemm_backends=a.gemm_backends,
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    with torch.inference_mode(), vendor_math():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        backend = RoutedWmma(ops=ops, fp4_decode="pair")
        packed, scales = {}, {}
        for name, n, k in (("w1", 2304, 5120), ("w3", 2304, 5120), ("w2", 5120, 2304)):
            packed[name] = [
                torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
                for _ in range(4)
            ]
            scales[name] = [
                torch.full((n, k // 32), 124, device="cuda", dtype=torch.uint8)
                for _ in range(4)
            ]
        projections = tuple(
            backend.register(packed[n], scales[n], bits=4) for n in ("w1", "w3", "w2")
        )

        def expand(name):
            weights = []
            for w, s in zip(packed[name], scales[name]):
                decoded = ops.expand_fp4_bf16(w, s, max_bytes=w.numel() * 4 + 4)
                assert decoded is not None
                weights.append(decoded)
            return torch.stack(weights)

        resident = {name: expand(name) for name in packed}

        def project(activation, weight):
            if a.matmul == "bmm":
                return torch.bmm(activation, weight.transpose(1, 2))
            return torch.stack(
                [torch.nn.functional.linear(x, w) for x, w in zip(activation, weight)]
            )

        if a.compile:
            project = torch.compile(
                project,
                fullgraph=True,
                dynamic=False,
                options={
                    "max_autotune": True,
                    "max_autotune_gemm_backends": a.gemm_backends,
                    "triton.cudagraphs": False,
                },
            )

        report["resident_expanded_bytes"] = sum(
            w.numel() * w.element_size() for w in resident.values()
        )
        for rows in a.rows:
            x = torch.randn(4 * rows, 5120, device="cuda", dtype=torch.bfloat16) * 0.1
            indices = torch.arange(4, device="cuda").repeat_interleave(rows)[:, None]
            routing = torch.rand(4 * rows, 1, device="cuda", dtype=torch.float32) * 1.5
            shared = torch.zeros_like(x)

            def packed_call():
                return backend.ffn(*projections, x, indices, routing, shared=shared)

            def vendor_call(transient):
                activation = backend.quantized_input(x).reshape(4, rows, 5120)
                wg = expand("w1") if transient else resident["w1"]
                gate = project(activation, wg).reshape(-1, 2304)
                del wg
                wu = expand("w3") if transient else resident["w3"]
                up = project(activation, wu).reshape(-1, 2304)
                del wu, activation
                hidden = backend.activation(gate, up, routing, 10.0)
                del gate, up
                activation = backend.quantized_input(hidden).reshape(4, rows, 2304)
                del hidden
                wd = expand("w2") if transient else resident["w2"]
                return project(activation, wd).reshape(-1, 5120)

            expected = packed_call()
            torch.cuda.synchronize()
            for mode, call in (
                ("packed_wmma", packed_call),
                ("vendor_resident", lambda: vendor_call(False)),
                ("vendor_transient", lambda: vendor_call(True)),
            ):
                report.update(status="measuring", current_rows=rows, current_mode=mode)
                save()
                torch.cuda.synchronize()
                first_began = time.monotonic()
                warm = call()
                torch.cuda.synchronize()
                first_seconds = time.monotonic() - first_began
                del warm
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                actual = call()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - initial
                assert torch.isfinite(actual).all()
                error = actual.float() - expected.float()
                nmse = float(
                    error.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                )
                assert nmse < 1e-4, (rows, mode, nmse)
                repeat = call()
                torch.cuda.synchronize()
                assert torch.equal(actual, repeat), (rows, mode, "nonrepeatable")
                del actual, repeat, error
                wall, gpu = [], []
                for _ in range(3):
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    began = time.monotonic()
                    start.record()
                    output = call()
                    end.record()
                    end.synchronize()
                    wall.append((time.monotonic() - began) * 1000)
                    gpu.append(start.elapsed_time(end))
                    del output
                ms = statistics.median(gpu)
                case = dict(
                    rows_per_expert=rows,
                    mode=mode,
                    gpu_ms=ms,
                    wall_ms=statistics.median(wall),
                    nmse=nmse,
                    repeat_exact=True,
                    first_call_seconds=first_seconds,
                    extra_torch_peak_bytes=peak,
                    effective_bf16_tflops=4 * rows * 3 * 5120 * 2304 * 2 / (ms * 1e9),
                )
                if a.profile:
                    trace = a.report.with_name(
                        f"{a.report.stem}-{rows}-{mode}.trace.json"
                    )
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        record_shapes=True,
                    ) as prof:
                        profiled = call()
                        torch.cuda.synchronize()
                    del profiled
                    prof.export_chrome_trace(str(trace))
                    events = json.loads(trace.read_text())["traceEvents"]
                    totals = {}
                    for event in events:
                        if event.get("cat") == "kernel" and event.get("ph") == "X":
                            item = totals.setdefault(
                                event["name"], dict(count=0, microseconds=0.0)
                            )
                            item["count"] += 1
                            item["microseconds"] += event["dur"]
                    assert totals, "GPU profiler yielded no kernel events"
                    target = Path(str(trace) + ".gz")
                    with gzip.open(target, "wb") as f:
                        f.write(trace.read_bytes())
                    trace.unlink()
                    case.update(
                        untimed_trace=str(target),
                        kernels=sorted(
                            (dict(name=k, **v) for k, v in totals.items()),
                            key=lambda x: -x["microseconds"],
                        ),
                    )
                report["cases"].append(case)
                save()
                print(json.dumps(case), flush=True)
        if a.compile:
            from torch._inductor.codecache import PyCodeCache

            sources = []
            for module in PyCodeCache.modules:
                path = Path(module.__file__)
                source = path.read_text()
                if "bmm" in source:
                    calls = [
                        line.strip()
                        for line in source.splitlines()
                        if "extern_kernels." in line or ".run(" in line
                    ]
                    if not calls:
                        continue  # Autotune candidate modules are not selected wrappers.
                    sources.append(
                        dict(
                            path=str(path),
                            sha256=hashlib.sha256(source.encode()).hexdigest(),
                            selected_calls=calls,
                        )
                    )
            report["compiled_sources"] = sources
        report.update(
            status="component_pass",
            memory_scope="peak delta excludes inputs, packed weights, reference output and resident baseline; transient includes each expansion/stack, no IO; no serving memory qualification",
        )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
