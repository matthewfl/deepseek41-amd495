"""Shared stateless Inductor regions for the native execution host.

Weight buffers are inputs, not captured per-expert constants. IO, cache policy
and request scheduling stay outside these GPU graphs. Compilation failures
propagate; no silent eager fallback is provided.
"""

import torch
import torch.nn.functional as F
from ds41_torch_ops import activation_quant, linear
from ds41_official_kernels import hc_split_sinkhorn


def expert(x, routing, w1, s1, w3, s3, w2, s2, limit: float, bits: int):
    q, s = activation_quant(x)
    gate = linear(q, s, w1, s1, bits).float()
    up = linear(q, s, w3, s3, bits).float()
    if limit > 0:
        gate = gate.clamp_max(limit)
        up = up.clamp(-limit, limit)
    hidden = (F.silu(gate) * up * routing).to(torch.bfloat16)
    q, s = activation_quant(hidden)
    return linear(q, s, w2, s2, bits)


def rms_norm(x, weight, eps: float):
    value = x.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return (weight * normalized).to(x.dtype)


def hc_mixes(x, fn, scale, base, norm_eps: float, hc: int, iters: int, eps: float):
    value = x.flatten(2).float()
    normalization = torch.rsqrt(value.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(value, fn) * normalization
    return hc_split_sinkhorn(mixes, scale, base, hc, iters, eps)


def _sum4(values):
    return (values[0] + values[1]) + (values[2] + values[3])


def hc_packed4(mixes, scale, base, eps: float, iters: int):
    # The ordinary 4x4 row/column reductions become ~40 separate kernels in
    # Inductor. Expose the fixed small matrix as scalar tensor channels so
    # all Sinkhorn iterations can be fused as pointwise work per token.
    pre = [torch.sigmoid(mixes[..., j] * scale[0] + base[j]) + eps for j in range(4)]
    post = [
        2 * torch.sigmoid(mixes[..., j + 4] * scale[1] + base[j + 4]) for j in range(4)
    ]
    matrix = []
    for row in range(4):
        values = [
            mixes[..., 8 + row * 4 + col] * scale[2] + base[8 + row * 4 + col]
            for col in range(4)
        ]
        maximum = torch.maximum(
            torch.maximum(values[0], values[1]), torch.maximum(values[2], values[3])
        )
        values = [(v - maximum).exp() for v in values]
        total = _sum4(values)
        matrix.append([v / total + eps for v in values])
    for step in range(iters):
        if step:
            totals = [_sum4(row) + eps for row in matrix]
            matrix = [[matrix[j][k] / totals[j] for k in range(4)] for j in range(4)]
        totals = [_sum4([matrix[j][k] for j in range(4)]) + eps for k in range(4)]
        matrix = [[matrix[j][k] / totals[k] for k in range(4)] for j in range(4)]
    return (
        torch.stack(pre, -1),
        torch.stack(post, -1),
        torch.stack([torch.stack(row, -1) for row in matrix], -2),
    )


def hc_mixes_packed_gemm(
    x, fn, scale, base, norm_eps: float, hc: int, iters: int, eps: float
):
    if hc != 4:
        return hc_mixes(x, fn, scale, base, norm_eps, hc, iters, eps)
    value = x.flatten(2).float()
    normalization = torch.rsqrt(value.square().mean(-1, keepdim=True) + norm_eps)
    return hc_packed4(F.linear(value, fn) * normalization, scale, base, eps, iters)


def hc_mixes_packed(
    x, fn, scale, base, norm_eps: float, hc: int, iters: int, eps: float
):
    if hc != 4:
        return hc_mixes(x, fn, scale, base, norm_eps, hc, iters, eps)
    value = x.flatten(2).float()
    normalization = torch.rsqrt(value.square().mean(-1, keepdim=True) + norm_eps)
    # A tiny output matrix with very long K selects a poor SGEMM in the
    # current ROCm library. Inductor can fuse a short-batch dot reduction
    # without materializing this broadcast product. Keep GEMM for larger M.
    if value.shape[0] * value.shape[1] <= 8:
        projection = (value.unsqueeze(-2) * fn).sum(-1)
    else:
        projection = F.linear(value, fn)
    mixes = projection * normalization
    return hc_packed4(mixes, scale, base, eps, iters)


def hc_pre(x, pre):
    return (pre.unsqueeze(-1) * x.float()).sum(2).to(x.dtype)


def hc_post(x, residual, post, comb):
    return (
        post.unsqueeze(-1) * x.unsqueeze(-2)
        + (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(2)
    ).to(x.dtype)


class CompiledMath:
    def __init__(self, hc_strategy="short_reduction"):
        self.hc_strategy = hc_strategy
        options = {"triton.cudagraphs": False}

        def build(function, extra=None, dynamic=False):
            return torch.compile(
                function,
                backend="inductor",
                fullgraph=True,
                dynamic=dynamic,
                options={**options, **(extra or {})},
            )

        self.expert = build(expert, dynamic=True)
        self.rms_norm = build(rms_norm, dynamic=True)
        strategies = {
            "reference": (hc_mixes, {}),
            "packed": (hc_mixes_packed_gemm, {}),
            "packed_fusion": (hc_mixes_packed_gemm, {"max_fusion_size": 4096}),
            "short_reduction": (hc_mixes_packed, {"max_fusion_size": 4096}),
        }
        if hc_strategy not in strategies:
            raise ValueError("invalid HC compilation strategy")
        function, hc_options = strategies[hc_strategy]
        self.hc_mixes = build(function, hc_options)
        self.hc_pre = build(hc_pre)
        self.hc_post = build(hc_post)
