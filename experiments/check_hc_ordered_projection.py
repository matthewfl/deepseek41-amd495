"""Actual saved HC inputs: source BLAS versus ascending scalar FP32 FMAs."""

import ctypes
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from ds41_native import NativeOps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--library", type=Path, default=Path("build/libds41_hc_ordered_probe.so")
)
parser.add_argument("--symbol", default="ds41_hc_ordered_projection")
args = parser.parse_args()
path = args.library
lib = ctypes.CDLL(str(path.resolve()))
fn = getattr(lib, args.symbol)
fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
fn.restype = ctypes.c_int
ops = NativeOps()
torch.backends.cuda.matmul.allow_tf32 = False
data = torch.load(
    "cache/layer36-native-controls.pt", map_location="cpu", weights_only=True
)


def measure(call):
    for _ in range(3):
        call()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(20):
        call()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / 20


records = []
with torch.inference_mode():
    for node in (0, 1):
        source = data["tensors"][f"hc_mixes:{node}:input:0"].cuda()
        weight = data["tensors"][f"hc_mixes:{node}:input:1"].cuda()
        for rows in (1, 5, 55):
            x = source[:, :rows].flatten(2).float().contiguous()
            output = torch.empty((1, rows, 24), device="cuda", dtype=torch.float32)

            def candidate():
                ops._check(
                    fn(
                        x.data_ptr(),
                        weight.data_ptr(),
                        output.data_ptr(),
                        rows,
                        24,
                        20480,
                        torch.cuda.current_stream().cuda_stream,
                    )
                )
                return output

            reference = F.linear(x, weight)
            actual = candidate()
            torch.cuda.synchronize()
            delta = actual - reference
            records.append(
                dict(
                    node=node,
                    rows=rows,
                    bitwise_differences=int(
                        (actual.view(torch.int32) != reference.view(torch.int32)).sum()
                    ),
                    elements=actual.numel(),
                    max_abs=float(delta.abs().max()),
                    nmse=float(
                        delta.square().sum() / reference.square().sum().clamp_min(1e-30)
                    ),
                    source_ms=measure(lambda: F.linear(x, weight)),
                    candidate_ms=measure(candidate),
                )
            )
print(
    json.dumps(
        dict(
            status="SCREEN_COMPLETE",
            symbol=args.symbol,
            records=records,
            scope="Saved actual HC inputs, ascending scalar FMA versus source F.linear. Numerical/order and component timing probe only; no model or serving qualification.",
        ),
        indent=2,
    )
)
