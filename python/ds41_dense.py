"""Native-storage adapters for special dense operations in the official model."""

import operator
import torch
from ds41_native import NativeOps


class Bf16Dense(torch.nn.Module):
    """BF16-stored weights with F32 accumulation and explicit output precision.

    F32 inputs are consumed directly; they are never rounded to BF16. F32
    output supports the released head and compressor/router arithmetic without
    a persistent or temporary expanded F32 weight matrix.
    """

    def __init__(self, weight, *, output_dtype=torch.float32, ops=None):
        super().__init__()
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise ValueError("BF16 dense requires a native BF16 matrix")
        if output_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("invalid BF16 dense output dtype")
        self.register_buffer("weight", weight)
        self.output_dtype = output_dtype
        self.ops = ops or NativeOps()
        self.native_payload_bytes = weight.numel() * 2

    def forward(self, x):
        return self.ops.bf16_linear(
            x.contiguous(), self.weight, output_dtype=self.output_dtype
        )


class Bf16Head(Bf16Dense):
    """Official head interface: last-position or full F32 logits, BF16 storage."""

    def forward(self, x, full_logits=False):
        full_logits = full_logits or getattr(self, "all_positions", False)
        if not full_logits:
            x = x[:, -1]
        return super().forward(x)


class GroupedOutputProjection(torch.nn.Module):
    """Block-diagonal attention projection using original FP8/E8M0 weights.

    The official conversion expands this matrix to BF16 for grouped einsum.
    Here each group's native block-scaled projection consumes its own FP8
    activations, producing BF16 outputs without a resident expanded matrix.
    """

    def __init__(self, dense, groups):
        super().__init__()
        groups = operator.index(groups)
        if dense.bits != 8 or groups <= 0 or dense.weight.shape[0] % groups:
            raise ValueError("invalid native grouped projection")
        self.rows_per_group = dense.weight.shape[0] // groups
        if self.rows_per_group % 32:
            raise ValueError("group boundaries must align with weight scale tiles")
        self.dense, self.groups = dense, groups
        self.native_payload_bytes = dense.native_payload_bytes

    def forward(self, x):
        if x.ndim < 2 or x.shape[-2:] != (self.groups, self.dense.weight.shape[1]):
            raise ValueError("grouped projection input geometry mismatch")
        outputs = []
        for group in range(self.groups):
            values, scales = self.dense.ops.quantize(x[..., group, :].contiguous())
            start = group * self.rows_per_group
            end = start + self.rows_per_group
            outputs.append(
                self.dense.ops.linear(
                    values,
                    scales,
                    self.dense.weight[start:end],
                    self.dense.scale[start // 32 : end // 32],
                    bits=8,
                )
            )
        return torch.stack(outputs, dim=-2)
