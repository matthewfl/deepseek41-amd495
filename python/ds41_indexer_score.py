"""Experimental fused native-BF16 index scoring, independent of KV/model policy."""

import ctypes as C
import hashlib
import operator
from pathlib import Path
import threading
import torch
from ds41_native import NativeOps


class FusedIndexerScore:
    def __init__(self, *, ops=None, library=None, max_output_bytes=512 << 20):
        self.ops = ops or NativeOps()
        self.device = torch.cuda.current_device()
        if (
            torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
            != "gfx1151"
        ):
            raise ValueError("fused index score currently requires gfx1151")
        self.owner = threading.get_ident()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.max_output_bytes = operator.index(max_output_bytes)
        if not 1 <= self.max_output_bytes <= 4 << 30:
            raise ValueError("invalid fused index score output budget")
        path = Path(
            library
            or Path(__file__).resolve().parents[1]
            / "build/libds41_indexer_score_probe.so"
        )
        self.library = C.CDLL(str(path))
        self.function = self.library.ds41_indexer_score
        self.function.argtypes = [C.c_void_p] * 4 + [C.c_int] * 6 + [C.c_void_p]
        self.function.restype = C.c_int
        self.identity = dict(
            library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            mode="fused_bf16_wmma_head_scores",
        )
        self.calls = 0
        self.peak_output_bytes = 0

    def __call__(self, q, keys, weights, *, first=0, ratio=1):
        first, ratio = operator.index(first), operator.index(ratio)
        tensors = (q, keys, weights)
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError("index scoring requires its owning thread/device/stream")
        if (
            q.ndim != 4
            or keys.ndim != 3
            or weights.ndim != 3
            or q.shape[-1] != 128
            or keys.shape[-1] != 128
            or keys.shape[0] != q.shape[0]
            or weights.shape != q.shape[:-1]
            or not 1 <= q.shape[0] <= 16
            or not 1 <= q.shape[1] <= 8192
            or not 1 <= q.shape[2] <= 128
            or not 1 <= keys.shape[1] <= 1048576
            or not 0 <= first <= 2**31 - 1 - q.shape[1]
            or not 1 <= ratio <= 128
            or any(
                t.dtype != torch.bfloat16
                or t.device.type != "cuda"
                or t.device.index != self.device
                or not t.is_contiguous()
                for t in tensors
            )
        ):
            raise ValueError("invalid contiguous BF16 index score operands/positions")
        b, rows, heads, _ = q.shape
        count = b * rows * keys.shape[1]
        if count >= 2**31 or q.numel() >= 2**31 or count * 2 > self.max_output_bytes:
            raise MemoryError("index score output exceeds admitted workspace")
        stream = self.ops._validate(tensors)
        output = torch.empty(
            (b, rows, keys.shape[1]), device=q.device, dtype=torch.bfloat16
        )
        self.ops._check(
            self.function(
                q.data_ptr(),
                keys.data_ptr(),
                weights.data_ptr(),
                output.data_ptr(),
                b,
                rows,
                keys.shape[1],
                heads,
                first,
                ratio,
                stream,
            )
        )
        current = torch.cuda.current_stream()
        for tensor in (*tensors, output):
            tensor.record_stream(current)
        self.calls += 1
        self.peak_output_bytes = max(self.peak_output_bytes, count * 2)
        return output

    def stats(self):
        return dict(
            **self.identity,
            calls=self.calls,
            max_output_bytes=self.max_output_bytes,
            peak_output_bytes=self.peak_output_bytes,
            scope="score output only; input/candidate/topk memory remains caller-owned"
        )
