"""Fullgraph Inductor HC/RMS and shared expert tests with profiling evidence."""

import argparse
import json
import time
import torch
from ds41_compiled import CompiledMath, hc_mixes, rms_norm
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_native import NativeOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument(
    "--hc-strategy",
    default="short_reduction",
    choices=("reference", "packed", "packed_fusion", "short_reduction"),
)
a = p.parse_args()
math = CompiledMath(a.hc_strategy)
torch.manual_seed(495)
records = []


def measure(call):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    start_clock = time.monotonic()
    samples = []
    for _ in range(31):
        if time.monotonic() - start_clock > 600:
            raise TimeoutError("component benchmark limit")
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        first.record()
        call()
        last.record()
        last.synchronize()
        samples.append(first.elapsed_time(last))
    return sorted(samples)[15]


with torch.inference_mode():
    for sequence in (1, 5):
        x = torch.randn((1, sequence, 4, 5120), device="cuda", dtype=torch.bfloat16)
        fn = torch.randn((24, 20480), device="cuda", dtype=torch.float32) * 0.01
        scale = torch.tensor([0.1, 0.2, 0.3], device="cuda", dtype=torch.float32)
        base = torch.randn((24,), device="cuda", dtype=torch.float32) * 0.1
        args = (x, fn, scale, base, 1e-20, 4, 20, 1e-6)
        first = time.monotonic()
        actual = math.hc_mixes(*args)
        torch.cuda.synchronize()
        compile_s = time.monotonic() - first
        expected = hc_mixes(*args)
        errors = [float((got - ref).abs().max()) for got, ref in zip(actual, expected)]
        assert all(
            torch.allclose(got, ref, atol=3e-7, rtol=3e-6)
            for got, ref in zip(actual, expected)
        ), errors
        eager = measure(lambda: hc_mixes(*args))
        compiled = measure(lambda: math.hc_mixes(*args))
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as trace:
            math.hc_mixes(*args)
            torch.cuda.synchronize()
        kernels = [
            e.name
            for e in trace.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        records.append(
            {
                "sequence": sequence,
                "compile_s": compile_s,
                "hc_max_abs_errors": errors,
                "eager_ms": eager,
                "compiled_ms": compiled,
                "speedup": eager / compiled,
                "gpu_kernel_count": len(kernels),
                "gpu_kernel_names": kernels,
            }
        )
        normx = x[:, :, 0, :].contiguous()
        weight = torch.randn(5120, device="cuda", dtype=torch.bfloat16)
        got = math.rms_norm(normx, weight, 1e-20)
        ref = rms_norm(normx, weight, 1e-20)
        assert torch.allclose(got.float(), ref.float(), atol=0.03125, rtol=0.008)
    checkpoint = NativeCheckpoint(a.catalog)
    matrices = {}
    for name in ("w1", "w2", "w3"):
        prefix = "layers.0.ffn.experts.0." + name
        matrices[name] = (
            checkpoint.tensor(prefix + ".weight", max_bytes=8 << 20),
            checkpoint.tensor(prefix + ".scale", max_bytes=1 << 20),
        )
    eager_module = NativeExpertModule(
        matrices, NativeOps(), checkpoint.metadata["source_identity"]
    )
    x = torch.randn((1, 5120), device="cuda", dtype=torch.bfloat16)
    route = torch.tensor([[1.5]], device="cuda", dtype=torch.float32)
    args = (x, route, *matrices["w1"], *matrices["w3"], *matrices["w2"], 10.0, 4)
    first = time.monotonic()
    got = math.expert(*args)
    torch.cuda.synchronize()
    compile_s = time.monotonic() - first
    ref = eager_module(x, route)
    error = got.float() - ref.float()
    nmse = float(error.square().sum() / ref.float().square().sum().clamp_min(1e-30))
    assert torch.isfinite(got.float()).all() and nmse < 1e-6, nmse
    eager = measure(lambda: eager_module(x, route))
    compiled = measure(lambda: math.expert(*args))
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as trace:
        math.expert(*args)
        torch.cuda.synchronize()
    kernels = [
        e.name
        for e in trace.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    checkpoint.close()
    print(
        json.dumps(
            {
                "status": "PASS",
                "backend": "inductor",
                "fullgraph": True,
                "cudagraphs": False,
                "hc_strategy": a.hc_strategy,
                "hc": records,
                "expert": {
                    "compile_s": compile_s,
                    "nmse": nmse,
                    "bf16_exact": int(
                        (got.view(torch.int16) == ref.view(torch.int16)).sum()
                    ),
                    "eager_ms": eager,
                    "compiled_ms": compiled,
                    "speedup": eager / compiled,
                    "gpu_kernel_count": len(kernels),
                    "gpu_kernel_names": kernels,
                },
                "scope": "Real fullgraph compiled HC/RMS and stateless native expert; component timing excludes IO, model and request scheduling",
            },
            indent=2,
        )
    )
