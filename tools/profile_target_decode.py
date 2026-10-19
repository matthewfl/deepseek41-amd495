"""One warm released-target decode profile; not a sustained TPS benchmark."""

import argparse
import math
from ds41_native import NativeOps
from collections import defaultdict
import gzip
import json
from pathlib import Path
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
runtime = TargetRuntime(a.catalog, max_context=128, expert_budget=32 << 30)
try:
    ids = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    for repetition in range(2):
        runtime.reset()
        token, _, _ = runtime.forward(ids)
        token, _, _ = runtime.forward(token.reshape(1, 1), ids.shape[1])
        int(token.item())
    runtime.reset()
    token, _, _ = runtime.forward(ids)
    int(token.item())
    before = runtime.pool.stats()["loads"]
    shapes = []
    original_linear = NativeOps.linear
    original_bf16 = NativeOps.bf16_linear

    def linear(self, x, xs, w, ws, *, bits):
        shapes.append(
            {
                "kind": f"fp{bits}",
                "rows": math.prod(x.shape[:-1]),
                "outputs": w.shape[0],
                "inputs": x.shape[-1],
                "native_weight_payload_bytes": w.numel() * w.element_size()
                + ws.numel() * ws.element_size(),
            }
        )
        return original_linear(self, x, xs, w, ws, bits=bits)

    def bf16(self, x, w, *, output_dtype=torch.bfloat16):
        shapes.append(
            {
                "kind": "bf16",
                "rows": math.prod(x.shape[:-1]),
                "outputs": w.shape[0],
                "inputs": x.shape[-1],
                "native_weight_payload_bytes": w.numel() * w.element_size(),
            }
        )
        return original_bf16(self, x, w, output_dtype=output_dtype)

    NativeOps.linear = linear
    NativeOps.bf16_linear = bf16
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        token, _, _ = runtime.forward(token.reshape(1, 1), ids.shape[1])
        int(token.item())
        torch.cuda.synchronize()
    NativeOps.linear = original_linear
    NativeOps.bf16_linear = original_bf16
    trace = Path("cache/target-decode-trace.json")
    profile.export_chrome_trace(str(trace))
    with trace.open("rb") as source, gzip.open(
        "records/target-decode-trace.json.gz", "wb"
    ) as target:
        while chunk := source.read(1 << 20):
            target.write(chunk)
    groups = defaultdict(lambda: {"count": 0, "gpu_us": 0.0})
    kernels = [
        event
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    for event in kernels:
        groups[event.name]["count"] += 1
        groups[event.name]["gpu_us"] += event.device_time_total
    native_events = sorted(
        [
            e
            for e in kernels
            if "ds41::gpu::fp4_matvec" in e.name
            or "ds41::gpu::fp8_matvec" in e.name
            or "ds41::gpu::bf16_linear<" in e.name
        ],
        key=lambda e: e.time_range.start,
    )
    assert len(native_events) == len(shapes), (len(native_events), len(shapes))
    matrix_groups = {}
    for shape, event in zip(shapes, native_events):
        assert shape["kind"] in event.name, (shape, event.name)
        key = (shape["kind"], shape["rows"], shape["outputs"], shape["inputs"])
        if key not in matrix_groups:
            matrix_groups[key] = {**shape, "calls": 0, "gpu_us": 0.0}
        matrix_groups[key]["calls"] += 1
        matrix_groups[key]["gpu_us"] += event.device_time_total
    rows = sorted(
        [{"kernel": name, **data} for name, data in groups.items()],
        key=lambda row: row["gpu_us"],
        reverse=True,
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "source_identity": runtime.checkpoint.metadata["source_identity"],
                "expert_loads_in_profile": runtime.pool.stats()["loads"] - before,
                "kernel_count": len(kernels),
                "summed_gpu_kernel_ms": sum(e.device_time_total for e in kernels)
                / 1000,
                "kernel_span_ms": (
                    max(e.time_range.end for e in kernels)
                    - min(e.time_range.start for e in kernels)
                )
                / 1000,
                "kernel_groups": rows,
                "native_matrix_groups": sorted(
                    matrix_groups.values(), key=lambda v: v["gpu_us"], reverse=True
                ),
                "shape_mapping": "Validated host call order paired with native kernel order on the owning stream; payload bytes are logical weight/scales, not measured DRAM traffic",
                "scope": "One warm decode after prefix, eager reference target, zero-load check; profiler alters host timing; identify operation bottlenecks only",
            },
            indent=2,
        )
    )
finally:
    runtime.close()
