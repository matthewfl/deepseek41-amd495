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


def stable_candidate_blocks(logits, compress_lens, topk_blocks, block_size, selector):
    """Official block maxima/newest-block pinning with deterministic tie order."""
    width = logits.shape[-1]
    scores = (
        torch.nn.functional.pad(logits, (0, -width % block_size), value=-torch.inf)
        .unflatten(-1, (-1, block_size))
        .amax(dim=-1)
    )
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(scores.shape[-1], device=logits.device) == last, torch.inf
    )
    indices = selector(scores.contiguous(), min(topk_blocks, scores.shape[-1]))
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, indices, scores.gather(-1, indices) > -torch.inf
    )
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class QueryTiledIndexer:
    def __init__(
        self,
        base,
        helpers,
        *,
        workspace_bytes=2 << 30,
        max_rows=128,
        selector=None,
        score_backend=None,
        activation_quantizer=None
    ):
        if activation_quantizer is not None and not callable(activation_quantizer):
            raise TypeError("activation quantizer must be callable")
        self.activation_quantizer = activation_quantizer
        self.base = weakref.ref(base)
        self.helpers = helpers
        self.original = base.forward.__func__
        self.workspace = operator.index(workspace_bytes)
        self.max_rows = operator.index(max_rows)
        if selector is not None and not callable(selector):
            raise TypeError("index selector must be callable")
        self.selector = selector
        if score_backend is not None and not callable(score_backend):
            raise TypeError("index score backend must be callable")
        self.score_backend = score_backend
        if not 16 << 20 <= self.workspace <= 4 << 30 or not 1 <= self.max_rows <= 512:
            raise ValueError("invalid indexer workspace/query tile")
        self.calls = self.fallbacks = self.tiles = self.peak_workspace = 0
        self.suffix_calls = 0
        self.continued_calls = 0

    def _quantize_activation(self, *args, **kwargs):
        return (self.activation_quantizer or fp4_act_quant)(*args, **kwargs)

    @torch.inference_mode()
    def continued(self, x, qr, latent, first, offset):
        """Explicit ratio1 late chunk; causal scores mask newly appended keys."""
        base = self.base()
        if (
            base is None
            or base.compress_ratio != 1
            or first < base.index_topk
            or not 2 <= x.shape[1] <= 16
            or base.freqs_cis is None
            or self.helpers.world_size != 1
        ):
            raise ValueError(
                "continued index chunk requires ratio1, established prefix and2..16rows"
            )
        b, rows, _ = x.shape
        if base.owns_k:
            if latent is None or latent.shape[:2] != (b, rows):
                raise ValueError("owned index chunk needs matching latent rows")
            k = base.k_norm(base.wk(latent))
            self.helpers.apply_rotary_emb(
                k[..., -base.rope_head_dim :], base.freqs_cis[first : first + rows]
            )
            self._quantize_activation(k, self.helpers.fp4_block_size, True)
            base.k_cache[:b, first : first + rows] = k
            self.helpers.shared_attn.index_k = base.k_cache
        result = self._queries(base, x, qr, first, offset, candidate_first=first)
        self.continued_calls += 1
        return result

    @torch.inference_mode()
    def __call__(self, x, qr, latent, start_pos, offset):
        base = self.base()
        if base is None:
            raise RuntimeError("indexer owner was released")
        if (
            self.selector is None
            and self.score_backend is None
            and (start_pos != 0 or x.shape[1] <= self.max_rows)
        ):
            self.fallbacks += 1
            return self.original(base, x, qr, latent, start_pos, offset)
        assert base.freqs_cis is not None
        if self.helpers.world_size != 1:
            raise ValueError("query tiled indexer requires single-device execution")
        b, sequence, _ = x.shape
        if start_pos and sequence != 1:
            raise ValueError("continued index scoring requires one logical position")
        ratio, rd = base.compress_ratio, base.rope_head_dim
        if base.owns_k and latent is not None:
            frequencies = (
                base.freqs_cis[: sequence - sequence % ratio : ratio]
                if start_pos == 0
                else base.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            k = base.k_norm(base.wk(latent))
            self.helpers.apply_rotary_emb(k[..., -rd:], frequencies)
            self._quantize_activation(k, self.helpers.fp4_block_size, True)
            begin = start_pos // ratio
            base.k_cache[:b, begin : begin + k.size(1)] = k
        if base.owns_k:
            self.helpers.shared_attn.index_k = base.k_cache
        return self._queries(
            base,
            x,
            qr,
            start_pos,
            offset,
            candidate_first=start_pos if start_pos else 0,
        )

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

    def _queries(self, base, x, qr, first, offset, *, candidate_first=0):
        b, sequence, _ = x.shape
        ratio, rd = base.compress_ratio, base.rope_head_dim
        end_position = first + sequence
        q = base.wq_b(qr).unflatten(-1, (base.n_local_heads, base.index_head_dim))
        self.helpers.apply_rotary_emb(q[..., -rd:], base.freqs_cis[first:end_position])
        self._quantize_activation(q, self.helpers.fp4_block_size, True)
        index_k = self.helpers.shared_attn.index_k[:b, : end_position // ratio]
        keys = index_k.shape[1]
        weights = base.weights_proj(x) * (base.softmax_scale * base.n_heads**-0.5)
        if not keys:
            if base.is_candidate_source:
                self.helpers.shared_attn.candidates = torch.empty(
                    (b, sequence, 0), device=x.device, dtype=torch.bool
                )
            return torch.empty((b, sequence, 0), device=x.device, dtype=torch.int32)
        # Fused scoring never materializes [query, head, key] tensors.
        # Keep a conservative per-key allowance for scores, unique priorities,
        # selection/masks plus per-query contiguous operands/top-k outputs.
        # Full-sequence queries/result/candidates are caller-owned, not tile scratch.
        slack = 4 << 20 if self.score_backend is not None else 0
        if self.score_backend is None:
            per_row = b * keys * (3 * base.n_local_heads * q.element_size() + 32)
        else:
            per_row = b * (
                keys * 32
                + base.n_local_heads
                * (q.shape[-1] * q.element_size() + weights.element_size())
                + min(base.index_topk, keys) * 32
            )
        rows = min(self.max_rows, (self.workspace - slack) // per_row)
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
            if self.score_backend is None:
                score = torch.einsum("bshd,btd->bsht", q[:, begin:end], index_k)
                score = (score.relu_() * weights[:, begin:end].unsqueeze(-1)).sum(dim=2)
            else:
                score = self.score_backend(
                    q[:, begin:end].contiguous(),
                    index_k.contiguous(),
                    weights[:, begin:end].contiguous(),
                    first=first + begin,
                    ratio=ratio,
                )
            lengths = (
                torch.arange(first + begin + 1, first + end + 1, device=x.device)
                // ratio
            ).view(1, -1, 1)
            score.masked_fill_(positions >= lengths, -torch.inf)
            if candidates is not None:
                if self.selector is None:
                    candidates[:, begin:end] = self.helpers.select_candidate_blocks(
                        score,
                        lengths,
                        base.candidate_topk_blocks,
                        base.candidate_block_size,
                    )
                else:
                    candidates[:, begin:end] = stable_candidate_blocks(
                        score,
                        lengths,
                        base.candidate_topk_blocks,
                        base.candidate_block_size,
                        self.selector,
                    )
            elif base.uses_candidates:
                score.masked_fill_(
                    ~self.helpers.shared_attn.candidates[
                        :,
                        first + begin - candidate_first : first + end - candidate_first,
                    ],
                    -torch.inf,
                )
            idx = (
                score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
                if self.selector is None
                else self.selector(score, topk)
            )
            result[:, begin:end] = torch.where(idx < lengths, idx + offset, -1).int()
            self.tiles += 1
            self.peak_workspace = max(
                self.peak_workspace, slack + (end - begin) * per_row
            )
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
            continued_calls=self.continued_calls,
            fallbacks=self.fallbacks,
            stable_selection=self.selector is not None,
            custom_activation_quantizer=self.activation_quantizer is not None,
            fused_scores=self.score_backend is not None,
            workspace_model=(
                "fused_score_selection_v2"
                if self.score_backend is not None
                else "head_intermediates_v1"
            ),
            workspace_scope="tile scratch estimate; full queries/results/candidates and driver/compiler workspace excluded",
            tiles=self.tiles,
            peak_score_workspace_charge=self.peak_workspace,
        )
