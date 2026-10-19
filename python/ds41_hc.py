"""Opt-in ordered HC projection; source weights, normalization and Sinkhorn stay F32."""

import ctypes
import hashlib
import math
from pathlib import Path
import torch


class OrderedHCProjection:
    def __init__(self, ops, library=None):
        path = Path(
            library
            or Path(__file__).resolve().parents[1] / "build/libds41_ordered_hc.so"
        )
        self.library = ctypes.CDLL(str(path))
        self.function = self.library.ds41_hc_ordered_projection64
        self.function.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.function.restype = ctypes.c_int
        self.ops = ops
        self.calls = self.fallbacks = 0
        self.identity = dict(
            mode="ordered_fp32_fma64",
            library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        ops.hc_projection_identity = dict(self.identity)

    def linear(self, x, weight):
        rows = math.prod(x.shape[:-1]) if x.ndim else 0
        if (
            x.dtype != torch.float32
            or weight.dtype != torch.float32
            or x.ndim < 2
            or x.shape[-1] != 20480
            or weight.shape != (24, 20480)
            or not 1 <= rows <= 128
            or x.device.type != "cuda"
            or weight.device != x.device
            or not x.is_contiguous()
            or not weight.is_contiguous()
            or x.data_ptr() % 16
            or weight.data_ptr() % 16
            or torch.backends.cuda.matmul.allow_tf32
        ):
            self.fallbacks += 1
            return None
        stream = self.ops._validate([x, weight])
        output = torch.empty((*x.shape[:-1], 24), dtype=torch.float32, device=x.device)
        self.ops._check(
            self.function(
                x.data_ptr(),
                weight.data_ptr(),
                output.data_ptr(),
                rows,
                24,
                20480,
                stream,
            )
        )
        self.calls += 1
        return output

    def stats(self):
        return dict(
            **self.identity, calls=self.calls, fallbacks=self.fallbacks, max_rows=128
        )
