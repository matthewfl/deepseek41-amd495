"""Opt-in ratio1 late-chunk index batching with per-position shared state.

Only independent compressor/index projections and causal index scoring batch.
Raw window writes and attention retain their existing position-by-position order.
"""

import torch
import torch.nn.functional as F
from ds41_official_kernels import fp4_act_quant


class BatchedChunkIndexer:
    def __init__(self):
        self.calls = self.rows = self.fallbacks = 0

    def prepare(self, base, helpers, states, x, qr, first):
        rows = x.shape[1]
        scorer = None if base.indexer is None else base.indexer.forward
        if (
            base.compress_ratio != 1
            or not base.is_index_source
            or not callable(getattr(scorer, "continued", None))
            or first < base.indexer.index_topk
            or getattr(base.indexer.wq_b, "decode_executor", None) is not None
            or not 2 <= rows <= 16
            or len(states) != rows
        ):
            self.fallbacks += 1
            return False
        if not base.is_kv_source and (
            states[0].index_k is None
            or states[0].compress_kv is None
            or any(
                state.index_k is not states[0].index_k
                or state.compress_kv is not states[0].compress_kv
                for state in states
            )
        ):
            self.fallbacks += 1
            return False
        indexer = base.indexer
        if indexer.uses_candidates and any(
            state.candidates is None for state in states
        ):
            self.fallbacks += 1
            return False
        previous = helpers.shared_attn
        merged = helpers.SharedAttentionRuntime()
        merged.index_k, merged.compress_kv = states[0].index_k, states[0].compress_kv
        if indexer.uses_candidates:
            end = first + rows
            merged.candidates = torch.cat(
                [
                    F.pad(
                        state.candidates[:, :1, : first + i + 1],
                        (0, end - first - i - 1),
                        value=False,
                    )
                    for i, state in enumerate(states)
                ],
                dim=1,
            )
        try:
            helpers.shared_attn = merged
            latent = base.compressor(x, first) if base.is_kv_source else None
            if indexer.freqs_cis is None:
                indexer.freqs_cis = base.freqs_cis
            selected = scorer.continued(x, qr, latent, first, base.window_size)
            if latent is not None:
                helpers.apply_rotary_emb(
                    latent[..., -base.rope_head_dim :],
                    base.freqs_cis[first : first + rows],
                )
                fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
                base.compress_kv_cache[: x.shape[0], first : first + rows] = latent
                merged.compress_kv = base.compress_kv_cache
            for i, state in enumerate(states):
                state.compress_kv, state.index_k = merged.compress_kv, merged.index_k
                state.topk_idxs = selected[:, i : i + 1]
                if indexer.is_candidate_source:
                    state.candidates = merged.candidates[:, i : i + 1, : first + i + 1]
            self.calls += 1
            self.rows += rows
            return True
        finally:
            helpers.shared_attn = previous

    def stats(self):
        return dict(
            mode="ratio1_causal_chunk_index",
            calls=self.calls,
            rows=self.rows,
            fallbacks=self.fallbacks,
        )
