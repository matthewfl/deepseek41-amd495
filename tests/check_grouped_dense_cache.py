"""Bounded grouped FP8 cache: source math, fallback, slicing and reclamation."""

import json
import torch
from ds41_checkpoint import NativeLinear
from ds41_native import NativeOps
from ds41_vendor import DenseVendorCache

ops = NativeOps()
torch.manual_seed(495081)
w = (torch.randn(96, 128, device="cuda") * 0.2).to(torch.float8_e4m3fn)
s = torch.full((3, 4), 124, device="cuda", dtype=torch.uint8)
dense = NativeLinear(w, s, 8, ops, "synthetic")
x = torch.randn(33, 128, device="cuda", dtype=torch.bfloat16)
cache = DenseVendorCache(96 * 128 * 2, grouped=True, workspace_bytes=128 << 10)
try:
    flags = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    expected = dense(x)
    candidate = cache.linear(dense, x)
    assert torch.equal(expected, candidate)
    assert torch.equal(cache.linear(dense, x, start=1, end=93), expected[:, 1:93])
    assert (
        cache.stats()["peak_workspace_bytes"] <= cache.stats()["workspace_budget_bytes"]
    )
    assert cache.linear(dense, x[:1]) is None
    assert flags == (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    noncontiguous = torch.randn(33, 256, device="cuda", dtype=torch.bfloat16)[:, ::2]
    assert not noncontiguous.is_contiguous()
    assert torch.equal(cache.linear(dense, noncontiguous), dense(noncontiguous))
    assert (
        cache.stats()["peak_workspace_bytes"] <= cache.stats()["workspace_budget_bytes"]
    )
    extreme = x.clone()
    extreme[-1].fill_(torch.finfo(torch.bfloat16).max)
    assert cache.linear(dense, extreme) is None
    cache.set_admission(False, reclaim=True)
    assert cache.stats()["resident_payload_bytes"] == 0
    assert cache.linear(dense, x) is None
    cache.set_admission(True)
    cache.workspace = x.shape[0] * 96 * 2
    assert cache.linear(dense, x) is None
    assert cache.stats()["resident_payload_bytes"] == 0
    cache.workspace = 128 << 10
    print(
        json.dumps(
            dict(
                status="PASS",
                exact_small_case=True,
                slice_exact=True,
                late_chunk_fallback=True,
                flags_restored=True,
                workspace_fallback_before_admission=True,
                cache=cache.stats(),
            ),
            indent=2,
        )
    )
finally:
    cache.close()
