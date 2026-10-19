"""Device FP8/E8M0 -> BF16 cache conversion, losslessness and rejection."""

import json
import torch
from ds41_native import NativeOps

ops = NativeOps()
with torch.inference_mode():
    raw = (
        torch.arange(256, device="cuda", dtype=torch.int32)
        .to(torch.uint8)
        .repeat(35, 1)
    )
    raw[(raw & 127) == 127] = 0
    weight = raw.view(torch.float8_e4m3fn)
    scales = torch.arange(16, device="cuda", dtype=torch.uint8).reshape(2, 8) + 115
    output = ops.expand_fp8_bf16(weight, scales.view(torch.float8_e8m0fnu))
    factors = torch.ldexp(
        torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
    )
    reference = (
        weight.float() * factors.repeat_interleave(32, 0)[:35].repeat_interleave(32, 1)
    ).to(torch.bfloat16)
    assert output is not None and torch.equal(
        output.view(torch.int16), reference.view(torch.int16)
    )
    assert torch.equal(
        output.float(),
        weight.float() * factors.repeat_interleave(32, 0)[:35].repeat_interleave(32, 1),
    )
    for value, scale in ((1 / 512, 0), (448, 254), (1, 255)):
        w = torch.full((32, 32), value, device="cuda").to(torch.float8_e4m3fn)
        s = torch.full((1, 1), scale, device="cuda", dtype=torch.uint8)
        assert ops.expand_fp8_bf16(w, s) is None
    nan_weight = torch.full((32, 32), 127, device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    assert (
        ops.expand_fp8_bf16(
            nan_weight, torch.full((1, 1), 127, device="cuda", dtype=torch.uint8)
        )
        is None
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        repeated = ops.expand_fp8_bf16(weight, scales)
    assert torch.equal(repeated.view(torch.int16), reference.view(torch.int16))
    print(
        json.dumps(
            dict(
                status="PASS",
                all_finite_fp8_codes_included=True,
                negative_zero_bits_preserved=True,
                exact_bf16_values=weight.numel(),
                partial_output_tile=True,
                underflow_overflow_nan_rejected=True,
                nondefault_stream_exact=True,
                scope="Small native conversion fixture; not full-model quality or GEMM arithmetic equivalence",
            ),
            indent=2,
        )
    )
