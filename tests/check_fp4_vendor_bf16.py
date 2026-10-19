"""FP4 expert projection feasibility: unchanged operands, vendor BF16 GEMM.

Synthetic component only. Include transient expansion cost; no expert cache,
serving integration, quantization change or full-model quality claim.
"""

import argparse
import json
import torch
from ds41_native import NativeOps
from ds41_vendor import vendor_linear, vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--native-expansion", action="store_true")
a = p.parse_args()
ops = NativeOps()
torch.manual_seed(495410)
records = []
with torch.inference_mode(), vendor_math():
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    for n, k in ((2304, 5120), (5120, 2304)):
        packed = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        scales = torch.randint(120, 131, (n, k // 32), device="cuda", dtype=torch.uint8)

        def expand():
            codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, k)
            factor = torch.ldexp(
                torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
            )
            values = table[codes.long()].reshape(n, k // 32, 32) * factor.unsqueeze(-1)
            return values.reshape(n, k).to(torch.bfloat16)

        python_expand = expand
        if a.native_expansion:

            def expand():
                result = ops.expand_fp4_bf16(packed, scales, max_bytes=n * k * 2 + 4)
                if result is None:
                    raise RuntimeError("native expansion rejected synthetic operands")
                return result

        weight = expand()
        oracle_weight = python_expand()
        assert torch.equal(weight.view(torch.int16), oracle_weight.view(torch.int16))
        del oracle_weight

        def measure(fn):
            for _ in range(2):
                fn()
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            first.record()
            for _ in range(10):
                fn()
            last.record()
            last.synchronize()
            return first.elapsed_time(last) / 10

        expansion_ms = measure(expand)
        for rows in (1, 5, 32, 128):
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
            values, xs = ops.quantize(x)
            factor = torch.ldexp(
                torch.ones_like(xs, dtype=torch.float32), xs.int() - 127
            )
            exact_x = (
                values.float().reshape(rows, k // 32, 32) * factor.unsqueeze(-1)
            ).reshape(rows, k)
            activation = exact_x.to(torch.bfloat16)
            assert torch.equal(exact_x, activation.float())

            def native():
                return ops.linear(values, xs, packed, scales, bits=4)

            def decode_activation():
                scale = torch.ldexp(
                    torch.ones_like(xs, dtype=torch.float32), xs.int() - 127
                )
                return (
                    (values.float().reshape(rows, k // 32, 32) * scale.unsqueeze(-1))
                    .reshape(rows, k)
                    .to(torch.bfloat16)
                )

            def converted():
                return vendor_linear(decode_activation(), expand())

            candidate, reference = vendor_linear(activation, weight), native()
            error = candidate.float() - reference.float()
            nmse = float(
                error.square().sum() / reference.float().square().sum().clamp_min(1e-30)
            )
            assert torch.isfinite(candidate).all() and nmse < 1e-5
            native_ms = measure(native)
            resident_ms = measure(lambda: vendor_linear(activation, weight))
            transient_ms = measure(converted)
            records.append(
                dict(
                    n=n,
                    k=k,
                    rows=rows,
                    nmse=nmse,
                    native_ms=native_ms,
                    resident_vendor_ms=resident_ms,
                    transient_vendor_ms=transient_ms,
                    expansion_ms=expansion_ms,
                    activation_expansion_ms=measure(decode_activation),
                    transient_speedup=native_ms / transient_ms,
                    bf16_payload_bytes=weight.numel() * 2,
                )
            )
print(
    json.dumps(
        dict(
            status="PASS",
            native_expansion=a.native_expansion,
            rows=records,
            common_native_activation_quantization_excluded=True,
            scope="Synthetic source-FP4/source-FP8-activation projections; vendor accumulation differs; Python expansion peak memory unbounded for model integration; no full-model qualification",
        ),
        indent=2,
    ),
    flush=True,
)
