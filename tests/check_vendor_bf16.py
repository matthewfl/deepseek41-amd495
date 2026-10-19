"""Vendor BF16 GEMM screen with losslessly expanded native FP8 operands."""

import json
import torch
import torch.nn.functional as F
from ds41_vendor import vendor_linear
from ds41_native import NativeOps

ops = NativeOps()
torch.manual_seed(49541)
records = []
with torch.inference_mode():
    for n, k in ((1024, 4096), (5120, 8192), (32768, 1280)):
        native_weight = (torch.randn(n, k, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        weight_scales = torch.randint(
            120, 132, ((n + 31) // 32, k // 32), device="cuda", dtype=torch.uint8
        )
        scale = torch.ldexp(
            torch.ones_like(weight_scales, dtype=torch.float32),
            weight_scales.int() - 127,
        )
        expanded_f32 = native_weight.float() * scale.repeat_interleave(32, 0)[
            :n
        ].repeat_interleave(32, 1)
        expanded = expanded_f32.to(torch.bfloat16)
        assert torch.equal(expanded.float(), expanded_f32)
        del expanded_f32
        for rows in (1, 5, 32, 128):
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
            values, scales = ops.quantize(x)
            activation_scale = torch.ldexp(
                torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
            )
            full_x = (
                values.float().reshape(rows, k // 32, 32)
                * activation_scale.unsqueeze(-1)
            ).flatten(1)
            vendor_x = full_x.to(torch.bfloat16)
            assert torch.equal(vendor_x.float(), full_x)
            reference = ops.linear(values, scales, native_weight, weight_scales, bits=8)
            candidate = vendor_linear(vendor_x, expanded)
            error = candidate.float() - reference.float()
            nmse = float(
                error.square().sum() / reference.float().square().sum().clamp_min(1e-30)
            )
            assert torch.isfinite(candidate).all() and nmse < 1e-5

            def measure(call):
                for _ in range(3):
                    call()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                for _ in range(10):
                    call()
                b.record()
                b.synchronize()
                return a.elapsed_time(b) / 10

            ref_ms = measure(
                lambda: ops.linear(values, scales, native_weight, weight_scales, bits=8)
            )
            candidate_ms = measure(lambda: vendor_linear(vendor_x, expanded))
            records.append(
                dict(
                    n=n,
                    k=k,
                    rows=rows,
                    fp8_weight_bytes=native_weight.numel() + weight_scales.numel(),
                    expanded_bf16_bytes=expanded.numel() * 2,
                    lossless_operands=True,
                    output_exact=bool(torch.equal(reference, candidate)),
                    output_nmse=nmse,
                    native_ms=ref_ms,
                    vendor_ms=candidate_ms,
                    speedup=ref_ms / candidate_ms,
                )
            )
print(
    json.dumps(
        dict(
            status="PASS",
            records=records,
            scope="Synthetic component; lossless BF16 operand expansion, changed GEMM accumulation; conversion and persistent-cache costs excluded from timing, no runtime enablement",
        ),
        indent=2,
    )
)
