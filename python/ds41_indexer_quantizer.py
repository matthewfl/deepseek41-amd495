"""Shape-polymorphic compiled source QAT for the indexer's 128-wide BF16 rows.

Flattening leading dimensions preserves each independent block32 group and
in-place ownership. It avoids separate graphs for every suffix length/rank.
Other layouts retain source semantics through the explicit reference fallback.
"""

import torch
from ds41_official_kernels import fp4_act_quant


def _quantize_rows(rows):
    # Keep the format constants out of Dynamo's dynamic scalar arguments.
    return fp4_act_quant(rows, 32, True)


class CompiledIndexerQuantizer:
    def __init__(self):
        self.compiled = torch.compile(
            _quantize_rows,
            fullgraph=True,
            dynamic=True,
            options={"triton.cudagraphs": False},
        )
        self.calls = self.fallbacks = 0

    def __call__(
        self, x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu
    ):
        if not (
            x.device.type == "cuda"
            and x.dtype == torch.bfloat16
            and x.ndim >= 1
            and x.numel() > 0
            and x.shape[-1] == 128
            and x.is_contiguous()
            and block_size == 32
            and inplace is True
            and scale_dtype == torch.float8_e8m0fnu
        ):
            self.fallbacks += 1
            return fp4_act_quant(x, block_size, inplace, scale_dtype)
        rows = x.view(-1, 128)
        torch._dynamo.mark_static(rows, 1)
        self.compiled(rows)
        self.calls += 1
        return x

    def stats(self):
        return dict(
            mode="source_fp4_block32_dynamic_flat128",
            calls=self.calls,
            fallbacks=self.fallbacks,
            scope="Contiguous BF16 128-wide in-place indexer rows; source fallback for other geometry",
        )
