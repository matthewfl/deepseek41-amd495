"""BF16-origin compressor projection with F32 pooling and original tail buffers.

Control adapted from DeepSeek inference/model.py (MIT; third_party/licenses/
DeepSeek-MIT.txt). This is an explicit approximate accumulation mode: source
weights/input values are preserved, but matrix reduction order can differ.
"""

import torch
from ds41_dense import Bf16Dense


class FixedCompressor(torch.nn.Module):
    def __init__(self, base, projection):
        super().__init__()
        ratio = base.compress_ratio
        if type(ratio) is not int or not 1 <= ratio <= 128:
            raise ValueError("unsupported compressor ratio")
        expected = torch.bfloat16 if ratio == 1 else torch.float32
        for name in ("wkv",) if ratio == 1 else ("wkv", "wgate"):
            linear = getattr(base, name)
            if (
                not isinstance(linear, Bf16Dense)
                or linear.weight.dtype != torch.bfloat16
                or linear.output_dtype != expected
            ):
                raise ValueError(
                    "native BF16 compressor storage/output contract required"
                )
        if projection.mode != "bf16_triton":
            raise ValueError("BF16-input/F32-output fixed projection required")
        self.base, self.projection = base, projection
        self.calls = 0

    @property
    def compress_ratio(self):
        return self.base.compress_ratio

    def forward(self, x, start_pos):
        base = self.base
        ratio = base.compress_ratio
        if (
            x.ndim != 3
            or x.dtype != torch.bfloat16
            or x.shape[-1] != base.wkv.weight.shape[1]
            or not x.shape[0]
            or not x.shape[1]
            or type(start_pos) is not int
            or start_pos < 0
            or (ratio > 1 and start_pos and x.shape[1] != 1)
        ):
            raise ValueError(
                "BF16-origin compressor rows and valid source position required"
            )
        bsz, seqlen, _ = x.shape
        if ratio > 1 and bsz > base.kv_state.shape[0]:
            raise ValueError("compressor batch exceeds state capacity")
        value = x.contiguous()
        kv = self.projection.linear(value, base.wkv.weight)
        self.calls += 1
        if ratio == 1:
            return base.norm(kv.to(x.dtype))
        score = self.projection.linear(value, base.wgate.weight)
        if start_pos == 0:
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                base.kv_state[:bsz, :remainder].copy_(kv[:, cutoff:])
                base.score_state[:bsz, :remainder].copy_(score[:, cutoff:])
            if cutoff == 0:
                return None
            kv = kv[:, :cutoff].unflatten(1, (-1, ratio))
            score = score[:, :cutoff].unflatten(1, (-1, ratio))
            pooled = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            slot = start_pos % ratio
            base.kv_state[:bsz, slot].copy_(kv.squeeze(1))
            base.score_state[:bsz, slot].copy_(score.squeeze(1))
            if (start_pos + 1) % ratio:
                return None
            pooled = (base.kv_state[:bsz] * base.score_state[:bsz].softmax(dim=1)).sum(
                dim=1, keepdim=True
            )
        return base.norm(pooled.to(x.dtype))
