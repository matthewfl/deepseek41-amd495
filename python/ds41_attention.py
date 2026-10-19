"""Explicit experimental fused sparse attention; native BF16 KV and F32 state.

No selection from compilation success alone. Real captures and shape tests are
recorded; full-model numerical/quality and 64K performance gates remain pending.
"""

import hashlib
import math
from pathlib import Path
import torch
from ds41_official_kernels import sparse_attn as reference


class FusedSparseAttention:
    def __init__(self):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if props.gcnArchName.split(":")[0] != "gfx1151" or props.warp_size != 32:
            raise ValueError("experimental attention requires gfx1151 wave32")
        from ds41_attention_kernel import sparse_attn

        self.function = sparse_attn
        self.calls = self.fallbacks = 0
        root = Path(__file__).resolve().parents[1]
        self.identity = dict(
            mode="tilelang_bf16_online64_head32_dim256_wave32",
            kernel_sha256=hashlib.sha256(
                (root / "python/ds41_attention_kernel.py").read_bytes()
            ).hexdigest(),
            reduction_sha256=hashlib.sha256(
                (root / "src/hip/tilelang_wave32_reduce.h").read_bytes()
            ).hexdigest(),
        )

    def __call__(self, q, kv, sink, ids, scale):
        # Reference validation/fallback retains the existing public contract.
        eligible = (
            q.ndim == 4
            and kv.ndim == 3
            and ids.ndim == 3
            and q.shape[0] == kv.shape[0]
            and q.shape[:2] == ids.shape[:2]
            and q.shape[-1] == kv.shape[-1] == 512
            and q.shape[2] % 32 == 0
            and sink.shape == (q.shape[2],)
            and q.shape[0] > 0
            and q.shape[1] > 0
            and q.shape[2] > 0
            and kv.shape[1] > 0
            and ids.shape[-1] > 0
            and q.dtype == kv.dtype == torch.bfloat16
            and sink.dtype == torch.float32
            and ids.dtype == torch.int32
            and q.device.type == "cuda"
            and all(
                t.device == q.device and t.is_contiguous() for t in (q, kv, sink, ids)
            )
            and math.isfinite(scale)
            and scale > 0
        )
        if not eligible:
            self.fallbacks += 1
            return reference(q, kv, sink, ids, scale)
        self.calls += 1
        return self.function(q, kv, sink, ids, scale)

    def stats(self):
        return dict(**self.identity, calls=self.calls, fallbacks=self.fallbacks)
