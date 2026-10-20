"""CPU cache-position/candidate-frame checks for deterministic indexer control.

QAT/RoPE are isolated here; real GPU Transformer validation remains separate.
"""

from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
from ds41_indexer import QueryTiledIndexer, stable_candidate_blocks
from ds41_index_topk import StableIndexTopK


class Base:
    def __init__(self, *, owner=True, ratio=2):
        self.owns_k = owner
        self.compress_ratio = ratio
        self.freqs_cis = torch.arange(32)
        self.rope_head_dim = 2
        self.n_local_heads = self.n_heads = 1
        self.index_head_dim = 32
        self.softmax_scale = 1.0
        self.index_topk = 2
        self.is_candidate_source = self.uses_candidates = False
        self.wk = self.k_norm = self.wq_b = lambda value: value
        self.weights_proj = lambda x: torch.ones(*x.shape[:-1], 1, dtype=torch.bfloat16)
        self.k_cache = torch.zeros(1, 16, 32, dtype=torch.bfloat16)

    def forward(self, *args):
        return "source fallback"


class IndexerFlowTests(unittest.TestCase):
    def setup_case(self, owner=True, ratio=2):
        base = Base(owner=owner, ratio=ratio)
        self.rotations = []
        helpers = SimpleNamespace(
            world_size=1,
            fp4_block_size=32,
            shared_attn=SimpleNamespace(index_k=None),
            apply_rotary_emb=lambda value, freq: self.rotations.append(freq.clone()),
        )
        scorer = QueryTiledIndexer(
            base,
            helpers,
            workspace_bytes=16 << 20,
            selector=StableIndexTopK(compiled=False),
        )
        return base, helpers, scorer

    def test_fused_score_backend_receives_global_positions_with_local_rows(self):
        base, helpers, scorer = self.setup_case(owner=False, ratio=1)
        helpers.shared_attn.index_k = torch.ones(1, 8, 32, dtype=torch.bfloat16)
        calls = []

        def backend(q, k, w, *, first, ratio):
            calls.append((q.shape, k.shape, w.shape, first, ratio))
            return torch.arange(k.shape[1], dtype=torch.bfloat16).reshape(1, 1, -1)

        scorer.score_backend = backend
        x = torch.ones(1, 1, 32, dtype=torch.bfloat16)
        with patch("ds41_indexer.fp4_act_quant", side_effect=lambda *a: None):
            result = scorer(x, x, None, 7, 13)
        self.assertEqual(calls[0][3:], (7, 1))
        self.assertEqual(result.tolist(), [[[19, 20]]])

    def test_custom_activation_quantizer_is_used_without_global_patch(self):
        base, helpers, scorer = self.setup_case(owner=False, ratio=1)
        helpers.shared_attn.index_k = torch.ones(1, 8, 32, dtype=torch.bfloat16)
        seen = []

        def quantizer(value, block, inplace):
            seen.append((value.shape, block, inplace))
            return value

        scorer.activation_quantizer = quantizer
        scorer.score_backend = lambda q, k, w, **kw: torch.arange(
            k.shape[1], dtype=torch.bfloat16
        ).reshape(1, 1, -1)
        x = torch.ones(1, 1, 32, dtype=torch.bfloat16)
        with patch(
            "ds41_indexer.fp4_act_quant",
            side_effect=AssertionError("reference unexpectedly called"),
        ):
            result = scorer(x, x, None, 7, 13)
        self.assertEqual(result.tolist(), [[[19, 20]]])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][1:], (32, True))
        self.assertTrue(scorer.stats()["custom_activation_quantizer"])

    def test_candidate_block_ties_pin_newest_and_drop_unreachable(self):
        selector = StableIndexTopK(compiled=False)
        score = torch.tensor(
            [[[1, 1, 1, 1, 1, 1, 1, -torch.inf]]], dtype=torch.bfloat16
        )
        mask = stable_candidate_blocks(score, torch.tensor([[[7]]]), 2, 2, selector)
        self.assertEqual(
            mask.tolist(), [[[True, True, False, False, False, False, True, True]]]
        )
        score.fill_(-torch.inf)
        score[..., :1] = 0
        mask = stable_candidate_blocks(score, torch.tensor([[[1]]]), 3, 2, selector)
        self.assertEqual(
            mask.tolist(), [[[True, True, False, False, False, False, False, False]]]
        )

    def test_owner_decode_appends_completed_group_at_global_offset(self):
        base, helpers, scorer = self.setup_case()
        for index in range(3):
            base.k_cache[:, index].fill_(index + 1)
        before = base.k_cache[:, :3].clone()
        latent = torch.full((1, 1, 32), 4.0, dtype=torch.bfloat16)
        with patch("ds41_indexer.fp4_act_quant", side_effect=lambda *a: None):
            result = scorer(
                torch.ones(1, 1, 32, dtype=torch.bfloat16),
                torch.ones(1, 1, 32, dtype=torch.bfloat16),
                latent,
                7,
                13,
            )
        self.assertTrue(torch.equal(base.k_cache[:, :3], before))
        self.assertTrue(torch.equal(base.k_cache[:, 3:4], latent))
        self.assertEqual(result.tolist(), [[[15, 16]]])
        self.assertEqual([r.tolist() for r in self.rotations], [[6], [7]])
        self.assertIs(helpers.shared_attn.index_k, base.k_cache)

    def test_initial_owner_keeps_unreachable_indices_invalid(self):
        base, helpers, scorer = self.setup_case()
        latent = (
            torch.arange(1, 5, dtype=torch.bfloat16)
            .reshape(1, 4, 1)
            .expand(1, 4, 32)
            .contiguous()
        )
        x = torch.ones(1, 8, 32, dtype=torch.bfloat16)
        with patch("ds41_indexer.fp4_act_quant", side_effect=lambda *a: None):
            result = scorer(x, x, latent, 0, 0)
        self.assertEqual(result[0, 0].tolist(), [-1, -1])
        self.assertEqual(result[0, 1].tolist(), [0, -1])
        self.assertEqual(result[0, -1].tolist(), [2, 3])
        self.assertEqual(self.rotations[0].tolist(), [0, 2, 4, 6])

    def test_decode_candidates_are_local_rows_suffix_candidates_global(self):
        for suffix in (False, True):
            base, helpers, scorer = self.setup_case(owner=False, ratio=1)
            base.uses_candidates = True
            helpers.shared_attn.index_k = (
                torch.arange(1, 9, dtype=torch.bfloat16)
                .reshape(1, 8, 1)
                .expand(1, 8, 32)
            )
            helpers.shared_attn.candidates = torch.zeros(
                1, 8 if suffix else 1, 8, dtype=torch.bool
            )
            helpers.shared_attn.candidates[:, 7 if suffix else 0, [0, 6]] = True
            x = torch.ones(1, 1, 32, dtype=torch.bfloat16)
            with patch("ds41_indexer.fp4_act_quant", side_effect=lambda *a: None):
                result = scorer.suffix(x, x, 7) if suffix else scorer(x, x, None, 7, 0)
            self.assertEqual(result.tolist(), [[[0, 6]]])

    def test_unselected_mode_keeps_original_short_decode_fallback(self):
        base, helpers, scorer = self.setup_case()
        scorer.selector = None
        x = torch.ones(1, 1, 32, dtype=torch.bfloat16)
        self.assertEqual(scorer(x, x, None, 7, 0), "source fallback")


if __name__ == "__main__":
    unittest.main()
