"""Real NativeOps dispatch, exact outputs, validation and bounded fallback."""

import json
import torch
from ds41_native import NativeOps

torch.manual_seed(4950421)
reference = NativeOps()
candidate = NativeOps(linear_kernel="fp4_integer")
original_prepare = candidate.integer_fp4_library.ds41_fp4_integer_prepare
calls = []


def prepare(*args):
    calls.append(1)
    return original_prepare(*args)


candidate.integer_fp4_library.ds41_fp4_integer_prepare = prepare
records = []
with torch.inference_mode():
    for rows, k, n in ((1, 5120, 2304), (3, 2304, 5120), (32769, 192, 1)):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q, s = reference.quantize(x)
        w = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        ws = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
        before = len(calls)
        expected = reference.linear(q, s, w, ws, bits=4)
        actual = candidate.linear(q, s, w, ws, bits=4)
        torch.cuda.synchronize()
        differences = int(
            (expected.view(torch.int16) != actual.view(torch.int16)).sum()
        )
        dispatched = len(calls) > before
        assert not differences
        assert dispatched == (q.numel() * 3 <= 16 << 20)
        records.append(
            dict(
                rows=rows,
                k=k,
                n=n,
                bitwise_differences=differences,
                candidate_dispatched=dispatched,
            )
        )
    # Invalid requests must fail before launching the candidate.
    before = len(calls)
    for bad in (q.float(), q[:, ::2]):
        try:
            candidate.linear(bad, s, w, ws, bits=4)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
    assert len(calls) == before
    # NativeOps permits contiguous byte matrices with an unaligned storage
    # offset. The vector-load candidate must fall back for those matrices.
    q, s = reference.quantize(torch.randn(1, 128, device="cuda", dtype=torch.bfloat16))
    w = torch.randint(0, 256, (97 * 64 + 1,), device="cuda", dtype=torch.uint8)[
        1:
    ].reshape(97, 64)
    ws = torch.full((97, 4), 127, device="cuda", dtype=torch.uint8)
    expected = reference.linear(q, s, w, ws, bits=4)
    actual = candidate.linear(q, s, w, ws, bits=4)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected) and len(calls) == before
    candidate.set_linear_kernel("reference")
    actual = candidate.linear(q, s, w, ws, bits=4)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
print(
    json.dumps(
        dict(
            status="PASS",
            records=records,
            invalid_requests_rejected_before_dispatch=True,
            unaligned_weight_fallback_exact=True,
            profile_reset_exact=True,
            workspace_cap_bytes=16 << 20,
        ),
        indent=2,
    )
)
