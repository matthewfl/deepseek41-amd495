"""Check actual ROCm PyTorch tensors against independently qualified fixtures."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import tempfile
import torch
from ds41_native import NativeOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--fixture", type=Path, required=True)
p.add_argument(
    "--linear-kernel", choices=["reference", "fp8_tiled"], default="reference"
)
a = p.parse_args()
ops = NativeOps(linear_kernel=a.linear_kernel)
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    subprocess.run(
        [str(a.fixture.resolve()), str(root)], check=True, capture_output=True
    )

    def read(name, dtype, shape):
        return (
            torch.frombuffer(bytearray((root / name).read_bytes()), dtype=dtype)
            .reshape(shape)
            .clone()
        )

    x = read("input.bf16", torch.bfloat16, (7, 96)).cuda()
    q, s = ops.quantize(x)
    assert torch.equal(
        q.view(torch.uint8).cpu(), read("activations.fp8", torch.uint8, (7, 96))
    )
    assert torch.equal(s.cpu(), read("activation_scales.e8m0", torch.uint8, (7, 3)))
    checked = 0
    for bits, outputs, weight_name, scale_name, out_name in [
        (4, 19, "weights.fp4", "weight_scales.e8m0", "output.bf16"),
        (8, 35, "dense_weights.fp8", "dense_scales.e8m0", "dense_output.bf16"),
    ]:
        w = read(
            weight_name,
            torch.uint8 if bits == 4 else torch.float8_e4m3fn,
            (outputs, 96 // (2 if bits == 4 else 1)),
        ).cuda()
        ws = read(
            scale_name, torch.uint8, (outputs if bits == 4 else (outputs + 31) // 32, 3)
        ).cuda()
        expected = read(out_name, torch.bfloat16, (7, outputs))
        actual = ops.linear(q, s, w, ws, bits=bits)
        assert torch.equal(
            actual.cpu().view(torch.int16), expected.view(torch.int16)
        ), f"{bits}-bit batched output differs"
        other = torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other):
            result = ops.linear(q, s, w, ws, bits=bits)
        del w, ws, actual
        gc.collect()
        other.synchronize()
        assert torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16))
        checked += expected.numel()

    def rejects(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError("invalid input accepted")

    rejects(lambda: ops.quantize(x.cpu()))
    rejects(lambda: ops.quantize(x[:, :95]))
    rejects(lambda: ops.quantize(x.float()))
    print(
        json.dumps(
            {
                "status": "PASS",
                "torch_version": torch.__version__,
                "rocm_version": torch.version.hip,
                "batched_rows": 7,
                "activation_codes_exact": 672,
                "activation_scales_exact": 21,
                "fp4_outputs_exact": 133,
                "fp8_outputs_exact": 245,
                "nondefault_stream_outputs_exact": checked,
                "scope": "Native HIP FFI executing ROCm PyTorch device tensors; qualified fixture comparisons, not full-model TPS",
            },
            indent=2,
        )
    )
