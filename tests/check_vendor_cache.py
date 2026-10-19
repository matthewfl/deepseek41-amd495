"""Derived dense cache: representation, LRU bounds, pressure and ownership."""

import json
import torch
from ds41_checkpoint import NativeLinear
from ds41_native import NativeOps
from ds41_vendor import DenseVendorCache

ops = NativeOps()
torch.manual_seed(410495)
size = 96 * 128 * 2
cache = DenseVendorCache(size + size // 2)
try:

    def matrix(tiny=False):
        weight = (torch.randn(96, 128, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        scales = torch.full((3, 4), 124, device="cuda", dtype=torch.uint8)
        if tiny:
            weight.fill_(1 / 512)
            scales.zero_()
        return NativeLinear(
            weight, scales.view(torch.float8_e8m0fnu), 8, ops, "synthetic"
        )

    a, b, tiny = matrix(), matrix(), matrix(True)
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16)
    first = cache.linear(a, x)
    ref = a(x)
    nmse = float(
        (first.float() - ref.float()).square().sum() / ref.float().square().sum()
    )
    assert nmse < 1e-5
    assert cache.stats()["resident_payload_bytes"] == size
    assert cache.linear(a, x, start=32, end=64).shape == (5, 32)
    assert cache.stats()["builds"] == 1
    cache.linear(b, x)
    assert cache.stats()["entries"] == 1 and cache.stats()["evictions"] == 1
    replay = cache.linear(a, x)
    assert torch.equal(first, replay)
    assert cache.stats()["resident_payload_bytes"] <= cache.budget
    assert cache.linear(a, x[:1]) is None
    assert cache.linear(tiny, x) is None
    assert cache.stats()["rejected_weights"] == 1
    cache.linear(a, x)
    before = torch.cuda.memory_allocated()
    cache.set_admission(False, reclaim=True)
    torch.cuda.synchronize()
    released = before - torch.cuda.memory_allocated()
    assert cache.stats()["resident_payload_bytes"] == 0 and released >= size
    assert cache.linear(a, x) is None
    cache.set_admission(True)
    assert torch.equal(first, cache.linear(a, x))
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            cache.linear(a, x)
        except RuntimeError:
            pass
        else:
            raise AssertionError("foreign stream accepted")
    assert cache.linear(a, torch.full_like(x, torch.finfo(torch.bfloat16).max)) is None
    cache.set_budget(0, reclaim=True)
    assert cache.stats()["resident_payload_bytes"] == 0
    print(
        json.dumps(
            dict(
                status="PASS",
                source_scales_dtype="F8_E8M0",
                native_vs_vendor_nmse=nmse,
                rebuild_exact=True,
                pressure_released_bytes=released,
                nonrepresentable_weights_rejected=True,
                extreme_activation_fallback=True,
                stats=cache.stats(),
                scope="Small derived cache resource/operator tests; no model-quality or performance qualification",
            ),
            indent=2,
        )
    )
finally:
    cache.close()
