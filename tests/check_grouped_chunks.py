"""Grouped projection tails, noncontiguous inputs and unpublished partial failure."""

import json
import torch
from ds41_checkpoint import NativeLinear
from ds41_native import NativeOps
from ds41_vendor import TransientFp4Projection

ops = NativeOps()
torch.manual_seed(495128)
with torch.inference_mode():
    weight = torch.randint(0, 256, (65, 32), dtype=torch.uint8, device="cuda")
    scale = torch.full((65, 2), 124, dtype=torch.uint8, device="cuda")
    dense = NativeLinear(weight, scale, 4, ops, "synthetic")
    executor = TransientFp4Projection(2 << 20, grouped=True)
    checked = 0
    for rows in (31, 32, 33, 65):
        x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)[:, ::2]
        assert not x.is_contiguous()
        actual = executor.linear(dense, x)
        expected = dense(x)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        checked += actual.numel()
    rows, n, k = 33, 65, 64
    fixed = 6 * n * k + 4 + 2 * rows * n
    per_row = 20 * k + 32 * (k // 32) + 4 * (k // 32) * n + 2 * n
    small = TransientFp4Projection(fixed + 7 * per_row, grouped=True)
    bounded_x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    bounded = small.linear(dense, bounded_x)
    assert torch.equal(bounded.view(torch.int16), dense(bounded_x).view(torch.int16))
    assert small.chunks == 5 and small.calls == 1
    assert small.peak_workspace_bytes <= small.budget
    calls, chunks = executor.calls, executor.chunks
    x = torch.zeros(33, 64, device="cuda", dtype=torch.bfloat16)
    x[32] = torch.inf
    settings = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    assert executor.linear(dense, x) is None
    assert executor.calls == calls and executor.chunks == chunks + 1
    assert settings == (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    assert executor.peak_workspace_bytes <= executor.budget
    print(
        json.dumps(
            dict(
                status="PASS",
                exact_outputs=checked,
                noncontiguous_inputs=True,
                partial_failure_unpublished=True,
                budget_selected_chunks=small.chunks,
                math_scope_restored=True,
                stats=executor.stats(),
            ),
            indent=2,
        ),
        flush=True,
    )
