"""Opt-in compiled HC collapse/expand, without broadcast residual intermediates.

This preserves the existing HC projection, normalization and Sinkhorn path.
Inductor must preserve eager precision casts and disable contraction; numerical
and memory qualification are separate from whole-model acceptance.
"""

import torch
from ds41_compiled import hc_pre, hc_post


class FusedHC:
    def __init__(self):
        options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
        self._pre = torch.compile(
            hc_pre, backend="inductor", fullgraph=True, dynamic=True, options=options
        )
        self._post = torch.compile(
            hc_post, backend="inductor", fullgraph=True, dynamic=True, options=options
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
            fullgraph=True,
            dynamic=True,
            cudagraphs=False,
            pre_calls=self.pre_calls,
            post_calls=self.post_calls,
            scope="HC pre/post only; original projection/normalization/Sinkhorn",
        )
