"""Deterministic BF16 index top-k using unique score/index priority keys.

The score/index ordering follows Gufo's topk_pack_key convention: higher numeric
score, then lower index, with signed zeros tied. BF16 needs only16score bits, so
our complete priority fits in positive signed48bits and can use Torch topk.
No score is requantized. NaNs are outside the indexer's valid-score contract.
"""

import operator
import torch


def priority_keys(score):
    bits = score.view(torch.int16).to(torch.int32) & 0xFFFF
    bits = torch.where((bits & 0x7FFF) == 0, 0, bits)
    ordered = torch.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits ^ 0x8000)
    positions = torch.arange(score.shape[-1], device=score.device, dtype=torch.int64)
    # Subtracting positions preserves the same ordering as OR-ing their inverse.
    # Avoid an unsigned 0xffffffff literal: Inductor's range propagation can
    # incorrectly attempt to represent that literal as signed int32 on ROCm.
    return (ordered.to(torch.int64) << 32) - positions


class StableIndexTopK:
    def __init__(self, *, compiled=True):
        self.priority = (
            torch.compile(
                priority_keys,
                backend="inductor",
                fullgraph=True,
                dynamic=True,
                options={"triton.cudagraphs": False},
            )
            if compiled
            else priority_keys
        )
        self.compiled = compiled
        self.calls = 0
        self.peak_priority_bytes = 0

    def __call__(self, score, k):
        k = operator.index(k)
        if (
            score.ndim < 1
            or score.dtype != torch.bfloat16
            or not score.is_contiguous()
            or not 1 <= k <= score.shape[-1]
            or score.shape[-1] >= 2**32
        ):
            raise ValueError(
                "contiguous BF16 scores and bounded positive top-k required"
            )
        keys = self.priority(score)
        selected = keys.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
        self.calls += 1
        self.peak_priority_bytes = max(self.peak_priority_bytes, keys.numel() * 8)
        return selected

    def stats(self):
        return dict(
            mode="bf16_unique_score_index_keys",
            compiled_priority=self.compiled,
            calls=self.calls,
            peak_priority_bytes=self.peak_priority_bytes,
            tie_order="lower_index",
            output_order="ascending_index",
            source_score_dtype="BF16",
        )
