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
        value = x.contiguous()
        if (
            value.ndim < 1
            or not value.shape[-1]
            or value.shape[-1] != self.weight.shape[1]
            or value.dtype not in (torch.bfloat16, torch.float32)
            or value.device != self.weight.device
            or value.device.type != "cuda"
            or value.numel() // value.shape[-1] <= 65535
        ):
            return self.ops.bf16_linear(
                value, self.weight, output_dtype=self.output_dtype
            )
        # The HIP kernel uses a bounded grid.y. Split independent rows without
        # changing any per-row reduction, dtype or source weight storage.
        flat = value.reshape(-1, value.shape[-1])
        output = torch.empty(
            (len(flat), self.weight.shape[0]),
            device=value.device,
            dtype=self.output_dtype,
        )
        for begin in range(0, len(flat), 65535):
            end = min(len(flat), begin + 65535)
            output[begin:end].copy_(
                self.ops.bf16_linear(
                    flat[begin:end], self.weight, output_dtype=self.output_dtype
                )
            )
        return output.reshape(*value.shape[:-1], self.weight.shape[0])


class Bf16Head(Bf16Dense):
    """Official head interface: last-position or full F32 logits, BF16 storage."""

    def forward(self, x, full_logits=False):
        full_logits = full_logits or getattr(self, "all_positions", False)
        if not full_logits:
            x = x[:, -1]
        return super().forward(x)


class NativeGate(torch.nn.Module):
    """DeepSeek gate postprocessing with a stable native BF16/F32 projection.

    Adapted from inference/model.py under third_party/licenses/DeepSeek-MIT.txt.
    The native projection avoids temporary F32 weights. The source-projection
    option retains the original projection/normalization and stabilizes only ties.
    """

    def __init__(
        self,
        base,
        *,
        ops=None,
        source_projection=False,
        pairwise_normalization=True,
        fixed_projection=None
    ):
        super().__init__()
        if (
            type(source_projection) is not bool
            or type(pairwise_normalization) is not bool
        ):
            raise ValueError("router math options must be boolean")
        self.base = base
        self.fixed_projection = fixed_projection
        self.pairwise_normalization = pairwise_normalization
        self.projection = None if source_projection else Bf16Dense(base.weight, ops=ops)

    def forward(self, x, image_mask=None):
        base = self.base
        fixed = getattr(self, "fixed_projection", None)
        if fixed is not None:
            value = x if fixed.input_dtype == torch.bfloat16 else x.float()
            scores = fixed.linear(value.contiguous(), base.weight)
        elif self.projection is None:
            scores = torch.nn.functional.linear(x.float(), base.weight.float())
        else:
            scores = self.projection(x.float())
        scores = scores / base.gate_temp
        if base.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif base.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = torch.nn.functional.softplus(scores).sqrt()
        bias = base.bias
        if image_mask is not None and base.bias_vl is not None:
            bias = torch.where(image_mask.unsqueeze(-1), base.bias_vl, bias)
        # ROCm topk can permute equal scores across identical calls. That
        # changes the normalization addition order and can amplify downstream
        # FP4 rounding. Stable descending sort resolves ties by expert ID.
        indices = torch.argsort(scores + bias, dim=-1, descending=True, stable=True)[
            :, : base.topk
        ]
        weights = scores.gather(1, indices)
        if base.norm_topk_prob and base.topk > 1:
            # Fixed pairwise F32 additions keep normalization independent of
            # the batch-dependent reduction selected by Torch.
            if self.pairwise_normalization:
                pieces = [weights[:, i : i + 1] for i in range(base.topk)]
                while len(pieces) > 1:
                    pieces = [
                        pieces[i] + pieces[i + 1] if i + 1 < len(pieces) else pieces[i]
                        for i in range(0, len(pieces), 2)
                    ]
                denominator = pieces[0]
            else:
                denominator = weights.sum(dim=-1, keepdim=True)
            weights /= denominator + 1e-20
        weights *= base.route_scale
        return weights, indices


class NativeRMSNorm(torch.nn.Module):
    """Fixed per-row F32 statistics, preserving source input/weight dtypes."""

    def __init__(self, base, *, ops):
        super().__init__()
        self.register_buffer("weight", base.weight)
        self.eps, self.ops = base.eps, ops

    def forward(self, x):
        return self.ops.rms(x.contiguous(), self.weight, self.eps)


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
        self.decode_executor = None
        self.native_payload_bytes = dense.native_payload_bytes

    def forward(self, x):
        if x.ndim < 2 or x.shape[-2:] != (self.groups, self.dense.weight.shape[1]):
            raise ValueError("grouped projection input geometry mismatch")
        if self.decode_executor is not None:
            result = self.decode_executor(self, x)
            if result is not None:
                return result
        return self.native_forward(x)

    def native_forward(self, x):
        """Original grouped path, also used by isolated operator autotuning."""
        outputs = []
        for group in range(self.groups):
            start = group * self.rows_per_group
            end = start + self.rows_per_group
            cache = self.dense.vendor_cache
            if cache is not None:
                result = cache.linear(
                    self.dense, x[..., group, :], start=start, end=end
                )
                if result is not None:
                    outputs.append(result)
                    continue
            values, scales = self.dense.ops.quantize(x[..., group, :].contiguous())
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
