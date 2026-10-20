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
        self.calls = self.fallbacks = self.score_reuse_calls = 0
        self.prefill_function = None
        self.score_reuse_scale = None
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

    def set_score_reuse(self, enabled, *, scale):
        if type(enabled) is not bool or not math.isfinite(scale) or scale <= 0:
            raise ValueError("boolean score reuse and positive finite scale required")
        if enabled:
            from ds41_attention_full_output import build_full_output, sparse_attn

            compiled = build_full_output(64, 512, scale)
            identity = dict(
                mode="prefill_shared_scores_online64_serial_parts",
                source_sha256=hashlib.sha256(
                    (
                        Path(__file__).with_name("ds41_attention_full_output.py")
                    ).read_bytes()
                ).hexdigest(),
                generated_source_sha256=hashlib.sha256(
                    compiled.get_kernel_source().encode()
                ).hexdigest(),
                scale=scale,
                geometry="batch1,heads64,rows128..8192,KV<=98304,topk128/640; other cases use original kernel",
            )
            # Publish only after successful compilation/provenance collection.
            self.prefill_function, self.score_reuse_scale = sparse_attn, scale
            self.identity["score_reuse"] = identity
        else:
            self.prefill_function, self.score_reuse_scale = None, None
            self.identity.pop("score_reuse", None)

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
        if (
            self.prefill_function is not None
            and q.shape[0] == 1
            and q.shape[2] == 64
            and 128 <= q.shape[1] <= 8192
            and kv.shape[1] <= 98304
            and ids.shape[-1] in (128, 640)
            and scale == self.score_reuse_scale
        ):
            self.score_reuse_calls += 1
            return self.prefill_function(q, kv, sink, ids, scale)
        return self.function(q, kv, sink, ids, scale)

    def stats(self):
        return dict(
            **self.identity,
            calls=self.calls,
            fallbacks=self.fallbacks,
            score_reuse_calls=self.score_reuse_calls
        )
