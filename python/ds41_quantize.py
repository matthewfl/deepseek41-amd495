"""CPU codec bridge: canonical native FP4 -> reusable ROCMFP2S sidecar payload.

No model-sized F32 expansion. Native code decodes at most one row per worker.
This codec is an explicit approximation, never the native/exact execution mode.
"""

import ctypes
from pathlib import Path
import torch

CODEC = "rocmfp2s-mix-search-v1"


class ExpertQuantizer:
    def __init__(self, library=None):
        self.library = ctypes.CDLL(
            str(
                library
                or Path(__file__).resolve().parents[1] / "build/libds41_quantize_ffi.so"
            )
        )
        pointer, size = ctypes.c_void_p, ctypes.c_size_t
        self.library.ds41_quantize_fp2.argtypes = (
            [pointer] * 3 + [size] * 2 + [pointer, ctypes.c_uint]
        )
        self.library.ds41_quantize_fp2.restype = ctypes.c_int
        self.library.ds41_decode_fp2.argtypes = [pointer] * 2 + [size] * 2
        self.library.ds41_decode_fp2.restype = ctypes.c_int
        self.library.ds41_quantize_error.restype = ctypes.c_char_p

    def check(self, status):
        if status:
            raise ValueError(self.library.ds41_quantize_error().decode())

    @staticmethod
    def host_byte(tensor):
        if (
            tensor.device.type != "cpu"
            or tensor.dtype not in (torch.uint8, torch.int8, torch.float8_e8m0fnu)
            or not tensor.is_contiguous()
        ):
            raise ValueError("contiguous CPU byte tensors required")

    def quantize(self, packed, scales, *, importance=None, workers=32):
        self.host_byte(packed)
        self.host_byte(scales)
        if packed.ndim != 2:
            raise ValueError("native FP4 matrix required")
        rows, width = packed.shape
        inputs = width * 2
        if (
            not 0 < rows <= 1 << 20
            or not 0 < inputs <= 8192
            or inputs % 32
            or scales.shape != (rows, inputs // 32)
        ):
            raise ValueError("invalid source FP4 shape/scales")
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("workers must be 1..32")
        if importance is not None:
            if (
                importance.device.type != "cpu"
                or importance.dtype != torch.float32
                or not importance.is_contiguous()
                or importance.shape != (inputs,)
            ):
                raise ValueError(
                    "importance must be a contiguous CPU F32 input-feature vector"
                )
        result = torch.empty((rows, inputs // 32, 10), dtype=torch.uint8)
        self.check(
            self.library.ds41_quantize_fp2(
                packed.data_ptr(),
                scales.data_ptr(),
                result.data_ptr(),
                rows,
                inputs,
                0 if importance is None else importance.data_ptr(),
                workers,
            )
        )
        return result

    def decode(self, packed):
        self.host_byte(packed)
        if packed.ndim != 3 or packed.shape[-1] != 10:
            raise ValueError("FP2S blocks must contain ten bytes")
        rows, groups, _ = packed.shape
        if not 0 < rows <= 1 << 20 or not 0 < groups <= 256:
            raise ValueError("invalid FP2S dimensions")
        output = torch.empty((rows, groups * 32), dtype=torch.float32)
        self.check(
            self.library.ds41_decode_fp2(
                packed.data_ptr(), output.data_ptr(), rows, groups * 32
            )
        )
        return output


class Fp2Linear(torch.nn.Module):
    def __init__(self, packed, ops):
        super().__init__()
        if packed.dtype != torch.uint8 or packed.ndim != 3 or packed.shape[-1] != 10:
            raise ValueError("invalid FP2S matrix")
        self.register_buffer("packed", packed)
        self.ops = ops

    def forward(self, x):
        values, scales = self.ops.quantize(x)
        return self.ops.fp2_linear(values, scales, self.packed)


class Fp2ExpertModule(torch.nn.Module):
    """Approximate expert with the official BF16/FP8 activation interfaces."""

    def __init__(self, matrices, ops, source_identity, *, limit=10):
        super().__init__()
        import math

        if not math.isfinite(limit) or limit < 0:
            raise ValueError("invalid SwiGLU limit")
        if set(matrices) != {"w1", "w2", "w3"}:
            raise ValueError("three expert projections required")
        for name, packed in matrices.items():
            setattr(self, name, Fp2Linear(packed, ops))
        self.limit, self.source_identity, self.codec = limit, source_identity, CODEC

    def forward(self, x, routing=1.0):
        gate, up = self.w1(x).float(), self.w3(x).float()
        if self.limit > 0:
            gate = gate.clamp_max(self.limit)
            up = up.clamp(-self.limit, self.limit)
        hidden = (torch.nn.functional.silu(gate) * up * routing).to(x.dtype)
        return self.w2(hidden)
