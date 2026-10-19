"""Exhaustive byte/scale check of packed-pair FP4 decoding; no checkpoint."""

import ctypes as C
import json
from pathlib import Path
import time
import torch
from ds41_native import NativeOps

torch.set_num_threads(32)
began = time.monotonic()
ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
lib = C.CDLL(str(Path("build/libds41_routed_wmma_probe.so").resolve()))
fn = lib.ds41_fp4_pair_probe
fn.argtypes, fn.restype = [C.c_void_p] * 3, C.c_int
with torch.inference_mode():
    output = torch.empty(65536, device="cuda", dtype=torch.int32)
    reference = torch.empty_like(output)
    ops._check(
        fn(
            output.data_ptr(),
            reference.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
    )
    torch.cuda.synchronize()
    assert torch.equal(output, reference), int((output != reference).sum())
    # Independent existing FP4 expansion oracle over finite, nonoverflow scales.
    weight = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(240, 1)
    scales = (
        torch.arange(8, 248, device="cuda", dtype=torch.uint8)[:, None]
        .expand(240, 16)
        .contiguous()
    )
    expected = ops.expand_fp4_bf16(weight, scales, max_bytes=1 << 20)
    assert expected is not None
    actual = output.view(torch.bfloat16).reshape(256, 512)[8:248]
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    torch.cuda.synchronize()
report = dict(
    status="pass",
    scope=__doc__,
    byte_scale_cases=65536,
    original_decoder_bit_exact=True,
    independent_expansion_cases=240 * 256,
    independent_expansion_bit_exact=True,
    seconds=time.monotonic() - began,
)
Path("records/fp4-pair-decode.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
