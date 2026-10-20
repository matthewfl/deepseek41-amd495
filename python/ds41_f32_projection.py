"""Bounded fixed-geometry vendor F32 projection for inference control paths.

Source weights remain BF16/F32. BF16-to-F32 expansion is lossless and transient.
There is no permanent derived-weight cache and no arithmetic-changing fallback.
Callers admit returned output storage separately from this operator's scratch.
"""

import hashlib
import math
import operator
from pathlib import Path
import threading
import torch
import torch.nn.functional as F
from ds41_vendor import vendor_math


class FixedF32Projection:
    def __init__(self, *, rows=128, workspace=64 << 20, reserve=256 << 20):
        self.rows = operator.index(rows)
        self.workspace = operator.index(workspace)
        self.reserve = operator.index(reserve)
        if (
            self.rows not in (32, 64, 128, 256)
            or not 0 <= self.workspace <= 512 << 20
            or self.reserve < 0
        ):
            raise ValueError("invalid fixed F32 projection limits")
        self.owner = threading.get_ident()
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.blas = str(torch.backends.cuda.preferred_blas_library())
        self.calls = self.chunks = self.peak_workspace = self.peak_output = 0
        self.identity = dict(
            mode="fixed_vendor_f32",
            rows=self.rows,
            workspace_bytes=self.workspace,
            preferred_blas=self.blas,
            torch_version=torch.__version__,
            hip_version=torch.version.hip,
            implementation_sha256=hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        )

    @torch.inference_mode()
    def linear(self, x, weight):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError(
                "fixed F32 projection requires owning thread/device/stream"
            )
        if (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
            or str(torch.backends.cuda.preferred_blas_library()) != self.blas
        ):
            raise RuntimeError("fixed F32 projection precision/backend changed")
        if (
            x.dtype != torch.float32
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or x.ndim < 2
            or weight.ndim != 2
            or x.shape[-1] != weight.shape[1]
            or x.device.type != "cuda"
            or x.device.index != self.device
            or weight.device != x.device
            or not x.is_contiguous()
            or not weight.is_contiguous()
        ):
            raise ValueError(
                "contiguous F32 inputs and native BF16/F32 weights required"
            )
        count = math.prod(x.shape[:-1])
        n, k = weight.shape
        if not 1 <= count <= 1 << 20 or not n or not k:
            raise ValueError("invalid fixed F32 projection geometry")
        conversion = n * k * 4 if weight.dtype == torch.bfloat16 else 0
        # Allocator blocks can exceed requested tensor sizes. Include an
        # explicit allowance instead of treating payload bytes as peak memory.
        charge = conversion + self.rows * (k + n) * 4 + (4 << 20)
        if charge > self.workspace:
            raise MemoryError("fixed F32 projection exceeds admitted scratch")
        output_bytes = count * n * 4
        free, _ = torch.cuda.mem_get_info(self.device)
        unused = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        if free + unused < charge + output_bytes + self.reserve:
            raise MemoryError("fixed F32 projection lacks output/scratch headroom")
        stream = torch.cuda.current_stream()
        x.record_stream(stream)
        weight.record_stream(stream)
        derived = weight.float()
        flat = x.reshape(count, k)
        output = torch.empty(count, n, device=x.device, dtype=torch.float32)
        with vendor_math():
            for first in range(0, count, self.rows):
                live = min(self.rows, count - first)
                padded = torch.zeros(self.rows, k, device=x.device, dtype=torch.float32)
                padded[:live].copy_(flat[first : first + live])
                projected = F.linear(padded, derived)
                output[first : first + live].copy_(projected[:live])
                del projected, padded
                self.chunks += 1
        self.calls += 1
        self.peak_workspace = max(self.peak_workspace, charge)
        self.peak_output = max(self.peak_output, output_bytes)
        return output.reshape(*x.shape[:-1], n)

    def stats(self):
        return dict(
            **self.identity,
            calls=self.calls,
            chunks=self.chunks,
            peak_workspace_bytes=self.peak_workspace,
            peak_output_bytes=self.peak_output,
            derived_weight_cache_bytes=0,
            memory_scope="scratch includes transient F32 weight, fixed input pad, GEMM output and4MiB allocator allowance; returned output separate; excludes vendor/driver workspace; unusual allocator policies need separate qualification"
        )
