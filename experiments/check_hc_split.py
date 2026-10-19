"""Gufo HC4 split vs Torch: coefficient error and timing, without model loading."""

import json
from pathlib import Path
import torch
from ds41_hc_split import NativeHCSplit
from ds41_official_kernels import hc_split_sinkhorn

torch.set_num_threads(32)
torch.manual_seed(4951017)
backend = NativeHCSplit(decode_only=False)
records = []
with torch.inference_mode():
    cases = []
    saved = Path("cache/layer36-native-controls.pt")
    if saved.exists():
        data = torch.load(saved, map_location="cpu", weights_only=True)
        from ds41_native import NativeOps

        ops = NativeOps()
        for node in (0, 1):
            x, fn, scale, base = [
                data["tensors"][f"hc_mixes:{node}:input:{i}"].cuda() for i in range(4)
            ]
            value = x[:, :1].flatten(2).float().contiguous()
            mixes = ops.f32_linear(value, fn.contiguous()) * ops.row_rsqrt(value, 1e-20)
            cases.append(
                (f"actual-node-{node}", mixes, scale.contiguous(), base.contiguous())
            )
    for rows in (1, 128, 2048, 65536):
        cases.append(
            (
                f"random-{rows}",
                torch.randn(1, rows, 24, device="cuda"),
                torch.randn(3, device="cuda"),
                torch.randn(24, device="cuda"),
            )
        )
    for name, mix, scale, base in cases:
        expected = hc_split_sinkhorn(mix, scale, base)
        actual = backend(mix, scale, base)
        errors = []
        for a, b in zip(actual, expected):
            assert torch.isfinite(a).all()
            errors.append(
                dict(
                    nmse=float(
                        (a - b).square().sum() / b.square().sum().clamp_min(1e-30)
                    ),
                    max_abs=float((a - b).abs().max()),
                    exact_values=int((a == b).sum()),
                    values=a.numel(),
                )
            )
        assert all(e["exact_values"] == e["values"] for e in errors)
        times = {}
        for mode, call in (
            ("eager", lambda: hc_split_sinkhorn(mix, scale, base)),
            ("gufo", lambda: backend(mix, scale, base)),
        ):
            for _ in range(3):
                call()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            for _ in range(20):
                call()
            end.record()
            end.synchronize()
            times[mode] = start.elapsed_time(end) / 20
        records.append(
            dict(name=name, rows=mix.shape[1], errors=errors, warm_gpu_region_ms=times)
        )
        print(json.dumps(records[-1]), flush=True)
Path("records/hc-split-torch-order.json").write_text(
    json.dumps(
        dict(
            status="component_pass",
            scope=__doc__,
            cases=records,
            backend=backend.stats(),
        ),
        indent=2,
    )
    + "\n"
)
