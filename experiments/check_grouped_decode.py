"""Full grouped projection adapter, random native FP8 weights, no checkpoint IO."""

import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_checkpoint import NativeLinear
from ds41_dense import GroupedOutputProjection
from ds41_grouped_decode import GroupedDecode

torch.set_num_threads(32)
torch.manual_seed(4951017)
ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
records = []
Path("records/grouped-decode.json").write_text(
    json.dumps(dict(status="running", cases=records)) + "\n"
)
with torch.inference_mode():
    w = torch.randn(8192, 4096, device="cuda").to(torch.float8_e4m3fn)
    s = torch.randint(116, 123, (256, 128), device="cuda", dtype=torch.uint8)
    dense = NativeLinear(w, s, 8, ops, "synthetic")
    grouped = GroupedOutputProjection(dense, 8)
    backends = {
        mode: GroupedDecode(128 << 20, ops=ops, mode=mode)
        for mode in ("bmm", "compiled", "autotune")
    }
    try:
        for rows in (1, 5, 16):
            x = torch.randn(1, rows, 8, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
            grouped.decode_executor = None
            expected = grouped(x)
            case = dict(
                rows=rows,
                groups=8,
                input_per_group=4096,
                output_per_group=1024,
                modes={},
            )
            for mode, backend in (("native_fp8", None), *backends.items()):
                grouped.decode_executor = backend
                started = time.monotonic()
                actual = grouped(x)
                torch.cuda.synchronize()
                first = time.monotonic() - started
                diff = actual.float() - expected.float()
                nmse = float(
                    diff.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                )
                assert torch.isfinite(actual).all() and nmse < 1e-6, (mode, rows, nmse)
                gpu = []
                wall = []
                for _ in range(3):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    start.record()
                    for _ in range(5):
                        actual = grouped(x)
                    end.record()
                    end.synchronize()
                    gpu.append(start.elapsed_time(end) / 5)
                    wall.append((time.monotonic() - started) * 1000 / 5)
                case["modes"][mode] = dict(
                    first_seconds=first,
                    median_gpu_ms=statistics.median(gpu),
                    median_wall_ms=statistics.median(wall),
                    nmse=nmse,
                    exact_values=int((actual == expected).sum()),
                    values=actual.numel(),
                )
            records.append(case)
            print(json.dumps(case), flush=True)
        # A longer prefill and disabled execution must leave the original path exact.
        x = torch.randn(1, 17, 8, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
        grouped.decode_executor = None
        expected = grouped(x)
        for backend in backends.values():
            grouped.decode_executor = backend
            assert torch.equal(grouped(x), expected)
            backend.active = False
            assert torch.equal(
                grouped(x[:, :1]), GroupedOutputProjection(dense, 8)(x[:, :1])
            )
        # Large finite BF16 inputs may not survive FP8-roundtrip staging in BF16.
        # They must use the canonical packed operator rather than overflow a temporary.
        extreme = torch.full(
            (1, 1, 8, 4096),
            torch.finfo(torch.bfloat16).max,
            device="cuda",
            dtype=torch.bfloat16,
        )
        grouped.decode_executor = None
        extreme_reference = grouped(extreme)
        for backend in backends.values():
            backend.active = True
            grouped.decode_executor = backend
            assert torch.equal(
                grouped(extreme).view(torch.int16), extreme_reference.view(torch.int16)
            )
        # A new geometry whose reference has nonfinite intermediates must not
        # put NaN into public tuning statistics or select an unqualified backend.
        nonfinite_input = torch.full(
            (1, 2, 8, 4096), 2.0**127, device="cuda", dtype=torch.bfloat16
        )
        grouped.decode_executor = None
        nonfinite_reference = grouped(nonfinite_input)
        assert not torch.isfinite(nonfinite_reference).all()
        grouped.decode_executor = backends["autotune"]
        nonfinite_actual = grouped(nonfinite_input)
        assert torch.equal(
            nonfinite_actual.view(torch.int16), nonfinite_reference.view(torch.int16)
        )
        json.dumps(backends["autotune"].stats(), allow_nan=False)
        grouped.decode_executor = None
        Path("records/grouped-decode.json").write_text(
            json.dumps(
                dict(
                    status="component_pass",
                    scope=__doc__ + " No model-quality approval.",
                    cases=records,
                    backends={mode: b.stats() for mode, b in backends.items()},
                    prefill_and_disabled_fallback_exact=True,
                    activation_overflow_fallback_exact=True,
                    nonfinite_reference_fallback_and_json=True,
                ),
                indent=2,
            )
            + "\n"
        )
    except BaseException as error:
        Path("records/grouped-decode.json").write_text(
            json.dumps(
                dict(status="failed", error=repr(error), cases=records), indent=2
            )
            + "\n"
        )
        raise
    finally:
        grouped.decode_executor = None
        for backend in backends.values():
            backend.close()
