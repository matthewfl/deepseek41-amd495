"""Fixed vendor BMM shape for single-token/chunk projection consistency.

Random native FP8 weights with losslessly expanded BF16 copies and native FP8
activation QAT. No checkpoint/model quality or runtime-wide qualification.
"""

import json
from pathlib import Path
import statistics
import time
import torch
from ds41_checkpoint import NativeLinear
from ds41_dense import GroupedOutputProjection
from ds41_grouped_decode import GroupedDecode
from ds41_native import NativeOps

torch.set_num_threads(32)
torch.manual_seed(4951017)
path = Path("records/fixed-dense-batch.json")
report = dict(status="running", scope=__doc__, compute_rows=5, cases=[])


def save():
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def measure(call):
    samples = []
    for _ in range(3):
        torch.cuda.synchronize()
        began = time.monotonic()
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        samples.append((time.monotonic() - began) * 1000 / 3)
    return statistics.median(samples)


save()
try:
    with torch.inference_mode():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        for name, groups, n, k in (
            ("wo_a", 8, 8192, 4096),
            ("wq_b", 1, 32768, 1280),
            ("wo_b", 1, 5120, 8192),
            ("shared_gate", 1, 2304, 5120),
            ("shared_down", 1, 5120, 2304),
        ):
            weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
            scales = torch.randint(
                116, 123, (n // 32, k // 32), device="cuda", dtype=torch.uint8
            )
            dense = NativeLinear(weight, scales, 8, ops, "synthetic:" + name)
            grouped = GroupedOutputProjection(dense, groups)
            backend = GroupedDecode(
                128 << 20, ops=ops, mode="bmm", max_rows=5, compute_rows=5
            )
            x = torch.randn(1, 5, groups, k, dtype=torch.bfloat16, device="cuda") * 0.1
            try:
                grouped.decode_executor = backend
                full = grouped(x)
                # Every prefix uses the same physical BMM dimensions/K order.
                for rows in (1, 2, 3, 4, 5):
                    actual = grouped(x[:, :rows])
                    assert torch.equal(actual, full[:, :rows]), (
                        name,
                        rows,
                        "prefix changed",
                    )
                # Sequential decode puts every token at physical row zero.
                # Prefix tests alone do not check this column-position effect.
                for index in range(5):
                    assert torch.equal(
                        grouped(x[:, index : index + 1]), full[:, index : index + 1]
                    ), (
                        name,
                        index,
                        "individual row changed",
                    )
                for rows in (1, 5):
                    value = x[:, :rows]
                    grouped.decode_executor = None
                    reference = grouped(value)
                    grouped.decode_executor = backend
                    actual = grouped(value)
                    error = float(
                        (actual.float() - reference.float()).square().sum()
                        / reference.float().square().sum().clamp_min(1e-30)
                    )
                    assert torch.isfinite(actual).all() and error < 1e-6
                    timings = {"native": [], "fixed_bmm": []}
                    for mode in ("native", "fixed_bmm", "fixed_bmm", "native"):
                        grouped.decode_executor = (
                            backend if mode == "fixed_bmm" else None
                        )
                        timings[mode].append(measure(lambda: grouped(value)))
                    case = dict(
                        name=name,
                        groups=groups,
                        n=n,
                        k=k,
                        rows=rows,
                        native_nmse=error,
                        all_prefixes_exact=True,
                        all_individual_rows_exact=True,
                        wall_ms={
                            key: statistics.median(values)
                            for key, values in timings.items()
                        },
                    )
                    case["speedup"] = (
                        case["wall_ms"]["native"] / case["wall_ms"]["fixed_bmm"]
                    )
                    report["cases"].append(case)
                    save()
                    print(json.dumps(case), flush=True)
                # Fixed compute is bounded; longer prefill and pressure use source.
                longer = (
                    torch.randn(1, 6, groups, k, dtype=torch.bfloat16, device="cuda")
                    * 0.1
                )
                grouped.decode_executor = None
                expected = grouped(longer)
                grouped.decode_executor = backend
                assert torch.equal(grouped(longer), expected)
                backend.set_admission(False)
                grouped.decode_executor = None
                expected = grouped(x[:, :1])
                grouped.decode_executor = backend
                assert torch.equal(grouped(x[:, :1]), expected)
            finally:
                grouped.decode_executor = None
                backend.close()
            del backend, grouped, dense, weight, scales
        report["status"] = "component_pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
