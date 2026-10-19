"""Actual vector dispatch, exact outputs, boundary fallback and stream checks."""

import json
import torch
from ds41_native import NativeOps

torch.manual_seed(4951021)
reference = NativeOps(linear_kernel="fp4_integer_fp8_tiled")
candidate = NativeOps(linear_kernel="fp4_integer_fp8_vector")
records = []
with torch.inference_mode():
    for n, k, rows, offset in (
        (2304, 5120, 1, False),
        (5120, 8192, 7, False),
        (2048, 96, 16, False),
        (2048, 96, 17, False),
        (2047, 64, 1, False),
        (2048, 8224, 1, False),
        (2048, 96, 1, True),
    ):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q, scales = reference.quantize(x)
        weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
        ws = torch.randint(
            120, 131, ((n + 31) // 32, k // 32), device="cuda", dtype=torch.uint8
        )
        if offset:
            shifted = torch.empty(q.numel() + 1, device="cuda", dtype=q.dtype)
            shifted[1:].copy_(q.reshape(-1))
            q = shifted[1:].reshape_as(q)
        before = candidate.kernel_stats()
        expected = reference.linear(q, scales, weight, ws, bits=8)
        actual = candidate.linear(q, scales, weight, ws, bits=8)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
        selected = (
            candidate.kernel_stats()["fp8_vector_calls"] > before["fp8_vector_calls"]
        )
        should_select = n >= 2048 and k <= 8192 and rows <= 16 and not offset
        assert selected == should_select, (n, k, rows, offset, selected)
        records.append(
            dict(
                n=n, k=k, rows=rows, offset=offset, vector_selected=selected, exact=True
            )
        )
    rejected = 0
    for operands in (
        (q.view(torch.uint8), scales, weight, ws),
        (q, scales.to(torch.int32), weight, ws),
        (q, scales, weight.t().contiguous().t(), ws),
        (q.cpu(), scales.cpu(), weight.cpu(), ws.cpu()),
    ):
        try:
            candidate.linear(*operands, bits=8)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("invalid operand was accepted")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        values, ss = reference.quantize(
            torch.randn(3, 96, device="cuda", dtype=torch.bfloat16)
        )
        w = torch.randn(2048, 96, device="cuda").to(torch.float8_e4m3fn)
        sw = torch.full((64, 3), 127, device="cuda", dtype=torch.uint8)
        a = candidate.linear(values, ss, w, sw, bits=8)
        b = reference.linear(values, ss, w, sw, bits=8)
    stream.synchronize()
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    candidate.set_linear_kernel("fp4_integer_fp8_tiled")
    before = candidate.kernel_stats()["fp8_vector_calls"]
    assert torch.equal(candidate.linear(values, ss, w, sw, bits=8), b)
    assert candidate.kernel_stats()["fp8_vector_calls"] == before
print(
    json.dumps(
        dict(
            status="PASS",
            cases=records,
            invalid_inputs_rejected=rejected,
            nondefault_stream_exact=True,
            reset_to_tiled_exact=True,
            stats=candidate.kernel_stats(),
            scope="Real NativeOps profile validation and guarded dispatch; no full-model or throughput claim.",
        ),
        indent=2,
    )
)
