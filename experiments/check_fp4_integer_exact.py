"""Finite native FP8 x FP4 integer decomposition; no model or dispatch change."""

import ctypes
import argparse
import hashlib
import json
from pathlib import Path
import torch
from ds41_native import NativeOps

torch.manual_seed(4950419)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--library", type=Path, default=Path("build/libds41_fp4_integer_probe.so")
)
parser.add_argument("--project-symbol", default="ds41_fp4_integer_project")
parser.add_argument("--serial-comparison", action="store_true")
args = parser.parse_args()
path = args.library
lib = ctypes.CDLL(str(path.resolve()))
prep = lib.ds41_fp4_integer_prepare
prep.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
prep.restype = ctypes.c_int
project = getattr(lib, args.project_symbol)
project.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
project.restype = ctypes.c_int
serial = (
    getattr(lib, "ds41_fp4_integer_serial_project") if args.serial_comparison else None
)
if serial is not None:
    serial.argtypes = project.argtypes
    serial.restype = ctypes.c_int
ops = NativeOps()
alternatives = {}
for name in ("native", "subgroup", "dot2"):
    symbol = "ds41_linear" if name == "native" else "ds41_linear_" + name
    function = getattr(ops.library, symbol)
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    function.restype = ctypes.c_int
    alternatives[name] = function


def measure(call):
    for _ in range(3):
        call()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(30):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 30


records = []
with torch.inference_mode():
    for n, k, rows, raw in (
        (16, 64, 256, "all_codes"),
        (16, 64, 256, "extreme_scales"),
        (32, 32, 1, False),
        (97, 128, 3, True),
        (2304, 5120, 1, False),
        (2304, 5120, 3, False),
        (5120, 2304, 1, False),
        (5120, 2304, 3, False),
    ):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q, s = ops.quantize(x)
        if raw in ("all_codes", "extreme_scales"):
            # All activation encodings and FP4 nibbles, including NaNs/zeros.
            raw_q = torch.arange(256, device="cuda", dtype=torch.int32).to(torch.uint8)
            q = raw_q[:, None].expand(rows, k).contiguous().view(torch.float8_e4m3fn)
            s.fill_(127)
        elif raw:
            # Include the full finite FP8 range, signed zeros and subnormals.
            q = torch.randint(0, 256, (rows, k), device="cuda", dtype=torch.uint8)
            q[(q & 127) == 127] = 0
            q[0, :32] = 128
            q = q.view(torch.float8_e4m3fn)
            s.fill_(127)
        w = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        ws = torch.randint(120, 131, (n, k // 32), device="cuda", dtype=torch.uint8)
        if raw in ("all_codes", "extreme_scales"):
            codes = torch.arange(16, device="cuda", dtype=torch.uint8)
            w = (codes * 17)[:, None].expand(n, k // 2).contiguous()
            ws.fill_(127)
            if raw == "extreme_scales":
                s[:, 0] = 0
                s[:, 1] = 254
                ws[:, 0] = 254
                ws[:, 1] = 0
                ws[0, 0] = 255
        digits = torch.empty(
            (rows * k // 32 * 3 * 8,), device="cuda", dtype=torch.int32
        )
        output = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.current_stream().cuda_stream

        def prepare():
            ops._check(prep(q.data_ptr(), digits.data_ptr(), rows, k, stream))

        def candidate(function=None):
            function = project if function is None else function
            ops._check(
                function(
                    q.data_ptr(),
                    digits.data_ptr(),
                    s.data_ptr(),
                    w.data_ptr(),
                    ws.data_ptr(),
                    output.data_ptr(),
                    rows,
                    n,
                    k,
                    stream,
                )
            )

        def combined():
            prepare()
            candidate()

        reference = ops.linear(q, s, w, ws, bits=4)
        alternate_output = torch.empty_like(reference)

        def alternate(function):
            ops._check(
                function(
                    q.data_ptr(),
                    s.data_ptr(),
                    w.data_ptr(),
                    ws.data_ptr(),
                    alternate_output.data_ptr(),
                    rows,
                    n,
                    k,
                    4,
                    stream,
                )
            )

        combined()
        torch.cuda.synchronize()
        differences = int(
            (output.view(torch.int16) != reference.view(torch.int16)).sum()
        )
        record = dict(
            n=n,
            k=k,
            rows=rows,
            raw_finite_codes=raw,
            bitwise_differences=differences,
            elements=output.numel(),
            temporary_bytes=digits.numel() * digits.element_size(),
        )
        if differences:
            print(json.dumps(dict(status="FAIL", case=record)), flush=True)
            raise AssertionError("integer decomposition changed native outputs")
        record["native_ms"] = measure(lambda: ops.linear(q, s, w, ws, bits=4))
        record["prepare_ms"] = measure(prepare)
        record["projection_ms"] = measure(candidate)
        record["combined_ms"] = measure(combined)
        record["speedup_including_prepare"] = (
            record["native_ms"] / record["combined_ms"]
        )
        record["preallocated_alternatives"] = {}
        if serial is not None:

            def combined_serial():
                prepare()
                candidate(serial)

            paired = []
            for name, call in (
                ("serial", combined_serial),
                ("candidate", combined),
                ("candidate", combined),
                ("serial", combined_serial),
            ):
                paired.append(dict(name=name, ms=measure(call)))
                assert not int(
                    (output.view(torch.int16) != reference.view(torch.int16)).sum()
                )
            record["paired_serial_comparison"] = paired
            record["speedup_vs_serial"] = sum(
                r["ms"] for r in paired if r["name"] == "serial"
            ) / sum(r["ms"] for r in paired if r["name"] == "candidate")
        for name, function in alternatives.items():
            alternate(function)
            torch.cuda.synchronize()
            record["preallocated_alternatives"][name] = dict(
                ms=measure(lambda: alternate(function)),
                bitwise_differences=int(
                    (
                        alternate_output.view(torch.int16)
                        != reference.view(torch.int16)
                    ).sum()
                ),
            )
        records.append(record)
print(
    json.dumps(
        dict(
            status="PASS",
            project_symbol=args.project_symbol,
            library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            records=records,
            scope="Finite synthetic component only; includes preparation, no model quality or runtime dispatch qualification",
        ),
        indent=2,
    )
)
