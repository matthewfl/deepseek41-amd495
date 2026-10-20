"""BF16-source router activations/weights, fixed BMM with F32 output.

Uses one official router matrix and random BF16 inputs. No activation downcast:
the F32 native reference receives an exact widening of those same BF16 values.
This is a projection probe, not a runtime integration or model quality claim.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_native import NativeOps
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument(
    "--compile", action="store_true", help="autotune the fixed BF16/F32-output BMM"
)
p.add_argument("--profile", action="store_true", help="separate128row kernel trace")
p.add_argument(
    "--gemm-backends", choices=("ATEN,TRITON", "TRITON"), default="ATEN,TRITON"
)
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
report = dict(
    status="setup",
    scope=__doc__,
    compiled=a.compile,
    gemm_backends=a.gemm_backends,
    cases=[],
)
try:
    with torch.inference_mode(), vendor_math():
        w = checkpoint.tensor("layers.0.ffn.gate.weight", max_bytes=8 << 20)
        bias = checkpoint.tensor("layers.0.ffn.gate.bias", max_bytes=1 << 20)
        ops = NativeOps()

        def project(pad, weight):
            return torch.bmm(pad[None], weight.T[None], out_dtype=torch.float32)[0]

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
        for rows in (128, 8192):
            x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)
            widened = x.float()
            expected = ops.bf16_linear(widened, w, output_dtype=torch.float32)

            def fixed(values):
                out = torch.empty(len(values), 384, device="cuda", dtype=torch.float32)
                for first in range(0, len(values), 128):
                    live = min(128, len(values) - first)
                    pad = torch.zeros(128, 5120, device="cuda", dtype=torch.bfloat16)
                    pad[:live].copy_(values[first : first + live])
                    result = project(pad, w)
                    out[first : first + live].copy_(result[:live])
                return out

            actual = fixed(x)
            replay = torch.cat([fixed(x[i : i + 1]) for i in range(5)])
            assert torch.equal(actual[:5], replay)
            delta = actual - expected
            nmse = float(
                delta.square().sum() / expected.square().sum().clamp_min(1e-30)
            )
            assert nmse < 1e-8 and torch.isfinite(actual).all()

            def ids(scores):
                return torch.argsort(
                    torch.nn.functional.softplus(scores).sqrt() + bias,
                    descending=True,
                    stable=True,
                )[:, :6]

            agree = int((ids(actual) == ids(expected)).all(-1).sum())
            timing = {}
            for mode, call in (
                (
                    "native_f32",
                    lambda: ops.bf16_linear(widened, w, output_dtype=torch.float32),
                ),
                ("fixed_bf16_f32_output", lambda: fixed(x)),
            ):
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    output = call()
                    torch.cuda.synchronize()
                    samples.append((time.monotonic() - start) * 1000)
                timing[mode] = statistics.median(samples)
            case = dict(
                rows=rows,
                nmse=nmse,
                top6_exact_rows=agree,
                row_replay_exact=True,
                wall_ms=timing,
            )
            report["cases"].append(case)
            print(json.dumps(case), flush=True)
        if a.profile:
            trace = a.report.with_suffix(".trace.json")
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
            ) as prof:
                fixed(x[:128])
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text())["traceEvents"]
            report["profile_kernels"] = [
                dict(name=e["name"], microseconds=e["dur"])
                for e in events
                if e.get("cat") == "kernel" and e.get("ph") == "X"
            ]
            assert report["profile_kernels"]
            target = Path(str(trace) + ".gz")
            with gzip.open(target, "wb") as f:
                f.write(trace.read_bytes())
            trace.unlink()
            report["untimed_trace"] = str(target)
        if a.compile:
            from torch._inductor.codecache import PyCodeCache

            report["compiled_sources"] = []
            for module in PyCodeCache.modules:
                source = Path(module.__file__).read_text()
                calls = [
                    line.strip()
                    for line in source.splitlines()
                    if "extern_kernels." in line or ".run(" in line
                ]
                if "bmm" in source and calls:
                    report["compiled_sources"].append(
                        dict(
                            path=module.__file__,
                            sha256=hashlib.sha256(source.encode()).hexdigest(),
                            selected_calls=calls,
                        )
                    )
        report.update(
            status="component_pass",
            source_identity=checkpoint.metadata["source_identity"],
            source_weight_dtype=str(w.dtype),
            source_activation_dtype=str(x.dtype),
            output_dtype=str(actual.dtype),
            bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    checkpoint.close()
    a.report.write_text(json.dumps(report, indent=2) + "\n")
