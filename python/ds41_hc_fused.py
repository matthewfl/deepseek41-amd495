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
        self.pre = torch.compile(
            hc_pre, backend="inductor", fullgraph=True, dynamic=True, options=options
        )
        self.post = torch.compile(
            hc_post, backend="inductor", fullgraph=True, dynamic=True, options=options
        )
