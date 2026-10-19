"""Opt-in Gufo HC4 Sinkhorn component, separate from ordered HC projection.

Coefficient arithmetic differs from the Torch reference; component error is not
model quality approval. Native BF16/F32 activation and weight storage stay intact.
"""

import ctypes as C
import hashlib
import math
from pathlib import Path
import threading
import torch
from ds41_native import NativeOps
from ds41_official_kernels import hc_split_sinkhorn


class NativeHCSplit:
    def __init__(self, *, ops=None, library=None, decode_only=True, torch_order=True):
        self.ops = ops or NativeOps()
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.owner = threading.get_ident()
        self.decode_only = decode_only
        self.torch_order = torch_order
        path = Path(
            library or Path(__file__).resolve().parents[1] / "build/libds41_hc_split.so"
        )
        self.library = C.CDLL(str(path))
        self.function = self.library.ds41_hc4_split
        self.function.argtypes = (
            [C.c_void_p] * 4 + [C.c_int] * 2 + [C.c_float, C.c_int, C.c_void_p]
        )
        self.function.restype = C.c_int
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.calls = self.fallbacks = 0

    def __call__(self, mixes, scale, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError("HC split requires its owning thread/device/stream")
        values = (mixes, scale, base)
        if (
            mixes.ndim != 3
            or hc_mult != 4
            or mixes.shape[-1] != 24
            or scale.shape != (3,)
            or base.shape != (24,)
            or not 1 <= math.prod(mixes.shape[:-1]) <= 1048576
            or not 1 <= sinkhorn_iters <= 128
            or not math.isfinite(eps)
            or eps <= 0
            or any(
                t.dtype != torch.float32
                or t.device.type != "cuda"
                or t.device.index != self.device
                or not t.is_contiguous()
                for t in values
            )
        ):
            raise ValueError(
                "contiguous same-device F32 HC4 operands/configuration required"
            )
        if self.decode_only and mixes.shape[:2] != (1, 1):
            self.fallbacks += 1
            return hc_split_sinkhorn(mixes, scale, base, hc_mult, sinkhorn_iters, eps)
        stream = self.ops._validate(values)
        packed = torch.empty_like(mixes)
        self.ops._check(
            self.function(
                packed.data_ptr(),
                mixes.data_ptr(),
                scale.data_ptr(),
                base.data_ptr(),
                math.prod(mixes.shape[:-1]),
                sinkhorn_iters,
                eps,
                int(self.torch_order),
                stream,
            )
        )
        for value in (*values, packed):
            value.record_stream(torch.cuda.current_stream())
        self.calls += 1
        return packed[..., :4], packed[..., 4:8], packed[..., 8:].unflatten(-1, (4, 4))

    def stats(self):
        return dict(
            mode="gufo_hc4_split",
            library_sha256=self.sha256,
            decode_only=self.decode_only,
            calls=self.calls,
            fallbacks=self.fallbacks,
            arithmetic=(
                "Torch reduction order"
                if self.torch_order
                else "Gufo original scalar F32"
            ),
        )
