"""Opaque native HIP ops with FakeTensor schemas for torch.compile.

Tensor shapes/precision stay visible to the compiler. Device work runs on its
current stream, with no weight copies or host synchronization in these ops.
Autograd is intentionally unsupported: serving uses inference mode.
"""

import threading
import torch
from ds41_native import NativeOps

_native = None
_lock = threading.Lock()


def native():
    global _native
    with _lock:
        if _native is None:
            _native = NativeOps()
    return _native


@torch.library.custom_op("ds41::activation_quant", mutates_args=(), device_types="cuda")
def activation_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return native().quantize(x)


@activation_quant.register_fake
def _(x):
    return (
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty(
            (*x.shape[:-1], x.shape[-1] // 32), device=x.device, dtype=torch.uint8
        ),
    )


@torch.library.custom_op("ds41::linear", mutates_args=(), device_types="cuda")
def linear(
    x: torch.Tensor, xs: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, bits: int
) -> torch.Tensor:
    return native().linear(x, xs, w, ws, bits=bits)


@linear.register_fake
def _(x, xs, w, ws, bits):
    return torch.empty(
        (*x.shape[:-1], w.shape[0]), device=x.device, dtype=torch.bfloat16
    )


@torch.library.custom_op("ds41::bf16_linear", mutates_args=(), device_types="cuda")
def bf16_linear(x: torch.Tensor, w: torch.Tensor, output_f32: bool) -> torch.Tensor:
    return native().bf16_linear(
        x, w, output_dtype=torch.float32 if output_f32 else torch.bfloat16
    )


@bf16_linear.register_fake
def _(x, w, output_f32):
    return torch.empty(
        (*x.shape[:-1], w.shape[0]),
        device=x.device,
        dtype=torch.float32 if output_f32 else torch.bfloat16,
    )


class CompilerOps:
    """NativeOps-compatible dispatch which remains inside a compiled graph."""

    def quantize(self, x):
        return activation_quant(x)

    def linear(self, x, xs, w, ws, *, bits):
        return linear(x, xs, w, ws, bits)

    def bf16_linear(self, x, w, *, output_dtype=torch.bfloat16):
        return bf16_linear(x, w, output_dtype == torch.float32)
