"""Bounded initial-prefill index scoring, adapted from official Indexer.forward.

DeepSeek MIT (third_party/licenses/DeepSeek-MIT.txt). Keep Q/K projection and
cache updates at their original batch sizes; tile only query score construction
and selection to avoid materializing [sequence,heads,context] for the full prompt.
GEMM tiling can change rounding. This is an explicit experimental execution mode.
"""

import math
import operator
import weakref
import torch
from ds41_official_kernels import fp4_act_quant


class QueryTiledIndexer:
    def __init__(self, base, helpers, *, workspace_bytes=2 << 30, max_rows=128):
        self.base = weakref.ref(base)
        self.helpers = helpers
        self.original = base.forward.__func__
        self.workspace = operator.index(workspace_bytes)
        self.max_rows = operator.index(max_rows)
        if not 16 << 20 <= self.workspace <= 4 << 30 or not 1 <= self.max_rows <= 512:
            raise ValueError("invalid indexer workspace/query tile")
        self.calls = self.fallbacks = self.tiles = self.peak_workspace = 0
        self.suffix_calls = 0

    @torch.inference_mode()
    def __call__(self, x, qr, latent, start_pos, offset):
        base = self.base()
        if base is None:
            raise RuntimeError("indexer owner was released")
        if start_pos != 0 or x.shape[1] <= self.max_rows:
            self.fallbacks += 1
            return self.original(base, x, qr, latent, start_pos, offset)
        assert base.freqs_cis is not None
        if self.helpers.world_size != 1:
            raise ValueError("query tiled indexer requires single-device execution")
        b, sequence, _ = x.shape
        ratio, rd = base.compress_ratio, base.rope_head_dim
        if base.owns_k and latent is not None:
            frequencies = base.freqs_cis[: sequence - sequence % ratio : ratio]
            k = base.k_norm(base.wk(latent))
            self.helpers.apply_rotary_emb(k[..., -rd:], frequencies)
            fp4_act_quant(k, self.helpers.fp4_block_size, True)
            base.k_cache[:b, : k.size(1)] = k
        if base.owns_k:
            self.helpers.shared_attn.index_k = base.k_cache
        return self._queries(base, x, qr, 0, offset)

    @torch.inference_mode()
    def suffix(self, x, qr, first, offset=0):
        base = self.base()
        first = operator.index(first)
        if (
            base is None
            or base.owns_k
            or base.is_candidate_source
            or base.compress_ratio != 1
            or first < 0
        ):
            raise ValueError(
                "suffix index scoring requires a non-owner decoder indexer"
            )
        if base.freqs_cis is None or self.helpers.shared_attn.index_k is None:
            raise RuntimeError("suffix index scoring requires source frequencies/keys")
        result = self._queries(base, x, qr, first, offset)
        self.suffix_calls += 1
        return result

    def _queries(self, base, x, qr, first, offset):
        b, sequence, _ = x.shape
        ratio, rd = base.compress_ratio, base.rope_head_dim
        end_position = first + sequence
        q = base.wq_b(qr).unflatten(-1, (base.n_local_heads, base.index_head_dim))
        self.helpers.apply_rotary_emb(q[..., -rd:], base.freqs_cis[first:end_position])
        fp4_act_quant(q, self.helpers.fp4_block_size, True)
        index_k = self.helpers.shared_attn.index_k[:b, : end_position // ratio]
        keys = index_k.shape[1]
        weights = base.weights_proj(x) * (base.softmax_scale * base.n_heads**-0.5)
        if not keys:
            if base.is_candidate_source:
                self.helpers.shared_attn.candidates = torch.empty(
                    (b, sequence, 0), device=x.device, dtype=torch.bool
                )
            return torch.empty((b, sequence, 0), device=x.device, dtype=torch.int32)
        # Simultaneous QK and weighted QK plus reduction/selection temporaries.
        per_row = b * keys * (3 * base.n_local_heads * q.element_size() + 32)
        rows = min(self.max_rows, self.workspace // per_row)
        if rows < 1:
            raise MemoryError("index score workspace cannot admit one query")
        topk = min(base.index_topk, keys)
        result = torch.empty((b, sequence, topk), dtype=torch.int32, device=x.device)
        candidates = (
            torch.empty((b, sequence, keys), dtype=torch.bool, device=x.device)
            if base.is_candidate_source
            else None
        )
        positions = torch.arange(keys, device=x.device)
        for begin in range(0, sequence, rows):
            end = min(sequence, begin + rows)
            score = torch.einsum("bshd,btd->bsht", q[:, begin:end], index_k)
            score = (score.relu_() * weights[:, begin:end].unsqueeze(-1)).sum(dim=2)
            lengths = (
                torch.arange(first + begin + 1, first + end + 1, device=x.device)
                // ratio
            ).view(1, -1, 1)
            score.masked_fill_(positions >= lengths, -torch.inf)
            if candidates is not None:
                candidates[:, begin:end] = self.helpers.select_candidate_blocks(
                    score,
                    lengths,
                    base.candidate_topk_blocks,
                    base.candidate_block_size,
                )
            elif base.uses_candidates:
                score.masked_fill_(
                    ~self.helpers.shared_attn.candidates[
                        :, first + begin : first + end
                    ],
                    -torch.inf,
                )
            idx = score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            result[:, begin:end] = torch.where(idx < lengths, idx + offset, -1).int()
            self.tiles += 1
            self.peak_workspace = max(self.peak_workspace, (end - begin) * per_row)
        if candidates is not None:
            self.helpers.shared_attn.candidates = candidates
        self.calls += 1
        return result

    def stats(self):
        return dict(
            mode="query_tiled_initial_prefill",
            workspace_bytes=self.workspace,
            max_query_rows=self.max_rows,
            calls=self.calls,
            suffix_calls=self.suffix_calls,
            fallbacks=self.fallbacks,
            tiles=self.tiles,
            peak_score_workspace_charge=self.peak_workspace,
        )
