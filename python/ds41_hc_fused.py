"""Opt-in compiled HC collapse/expand, without broadcast residual intermediates.

This preserves the existing HC projection, normalization and Sinkhorn path.
Inductor must preserve eager precision casts and disable contraction; numerical
and memory qualification are separate from whole-model acceptance.
"""

import torch


def hc_pre_ordered(x, weights):
    # Match eager Reduce.cuh's four accumulator combine order explicitly.
    # A generic compiled sum may choose a different tree at BF16 midpoints.
    value = weights[..., 0, None] * x[..., 0, :].float()
    for index in range(1, x.shape[-2]):
        value = value + weights[..., index, None] * x[..., index, :].float()
    return value.to(x.dtype)


def hc_post_ordered(x, residual, weights, comb):
    value = comb[..., 0, :, None] * residual[..., 0, None, :].float()
    for index in range(1, residual.shape[-2]):
        value = (
            value + comb[..., index, :, None] * residual[..., index, None, :].float()
        )
    return (weights.unsqueeze(-1) * x.unsqueeze(-2) + value).to(x.dtype)


class FusedHC:
    def __init__(self):
        options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
        self._pre = torch.compile(
            hc_pre_ordered,
            backend="inductor",
            fullgraph=True,
            dynamic=True,
            options=options,
        )
        self._post = torch.compile(
            hc_post_ordered,
            backend="inductor",
            fullgraph=True,
            dynamic=True,
            options=options,
        )
        self.pre_calls = self.post_calls = 0

    def pre(self, x, weights):
        result = self._pre(x, weights)
        self.pre_calls += 1
        return result

    def post(self, x, residual, weights, comb):
        result = self._post(x, residual, weights, comb)
        self.post_calls += 1
        return result

    def stats(self):
        return dict(
            backend="inductor",
            eager_precision_casts=True,
            reduction_order="ascending_hc_left_fold",
            fullgraph=True,
            dynamic=True,
            cudagraphs=False,
            pre_calls=self.pre_calls,
            post_calls=self.post_calls,
            scope="HC pre/post only; original projection/normalization/Sinkhorn",
        )
