"""Transient FP4 projection: logical cap, ownership and no retained source module."""

import gc
import json
import weakref
import torch
from ds41_checkpoint import NativeLinear
from ds41_native import NativeOps
from ds41_vendor import TransientFp4Projection

ops = NativeOps()
with torch.inference_mode():
    weight = torch.randint(0, 256, (64, 32), dtype=torch.uint8, device="cuda")
    scale = torch.full((64, 2), 124, dtype=torch.uint8, device="cuda")
    dense = NativeLinear(weight, scale, 4, ops, "synthetic")
    x = torch.randn(6, 64, dtype=torch.bfloat16, device="cuda")
    charge = 64 * 64 * 2 + 4 + 20 * 6 * 64 + 32 * 6 * 2 + 2 * 6 * 64
    executor = TransientFp4Projection(charge)
    actual = executor.linear(dense, x)
    expected = dense(x)
    nmse = float(
        (actual.float() - expected.float()).square().sum()
        / expected.float().square().sum()
    )
    assert nmse < 1e-5
    assert executor.stats()["peak_workspace_bytes"] == charge
    assert executor.linear(dense, x[:1]) is None
    executor.budget = charge - 1
    assert executor.linear(dense, x) is None
    executor.budget = charge
    executor.allow_admission = False
    assert executor.linear(dense, x) is None
    executor.allow_admission = True
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            executor.linear(dense, x)
        except RuntimeError:
            pass
        else:
            raise AssertionError("foreign stream accepted")
    owner = weakref.ref(dense)
    del dense
    gc.collect()
    assert owner() is None
    torch.cuda.synchronize()
    print(
        json.dumps(
            dict(
                status="PASS",
                nmse=nmse,
                workspace_cap=True,
                single_row_fallback=True,
                admission_pause=True,
                no_source_module_retained=True,
                stats=executor.stats(),
            ),
            indent=2,
        ),
        flush=True,
    )
