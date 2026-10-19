"""CPU regressions for optional bank dispatch and shared tiled-prefill storage."""

from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import torch
from ds41_model import NativeAttention


class AttentionBankDispatchTests(unittest.TestCase):
    def test_prefill_tiles_reuse_one_combined_bank(self):
        x = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
        compressed = torch.ones(1, 3, 2)
        indices = torch.zeros(1, 6, 1, dtype=torch.int32)
        base = SimpleNamespace(
            rope_head_dim=0,
            n_local_heads=1,
            head_dim=2,
            n_local_groups=1,
            compress_ratio=1,
            attn_sink=torch.zeros(1),
            softmax_scale=1.0,
            wq_b=lambda value: value,
            wo_a=lambda value: value,
            wo_b=lambda value: value,
            _window_kv=lambda *args: (x, indices),
            _compress_kv=lambda *args: (compressed, indices),
        )
        banks = []

        def attend(q, kv, sink, ids, scale):
            banks.append(kv)
            self.assertTrue(torch.equal(kv, torch.cat((x, compressed), dim=1)))
            return q.clone()

        selected = Mock(
            side_effect=AssertionError("decode gather used in tiled prefill")
        )
        block = NativeAttention(
            base,
            SimpleNamespace(apply_rotary_emb=lambda *args: None),
            attention=attend,
            prefill_chunk_rows=2,
            attention_banks=selected,
        )
        actual = block._prefill_chunked(x, x, torch.zeros(6, 1))
        self.assertTrue(torch.equal(actual, x))
        self.assertEqual(len(banks), 3)
        self.assertEqual(len({bank.data_ptr() for bank in banks}), 1)
        selected.assert_not_called()

    def test_compressed_dispatch_and_window_only_fallback(self):
        base = SimpleNamespace(attn_sink=torch.zeros(1), softmax_scale=0.5)
        selected, ordinary = Mock(), Mock()
        block = NativeAttention(
            base, None, attention=ordinary, attention_banks=selected
        )
        q, window, compressed, ids = (object() for _ in range(4))
        self.assertIs(block._attend(q, window, compressed, ids), selected.return_value)
        selected.assert_called_once_with(
            q, window, compressed, base.attn_sink, ids, 0.5
        )
        ordinary.assert_not_called()
        self.assertIs(block._attend(q, window, None, ids), ordinary.return_value)
        ordinary.assert_called_once_with(q, window, base.attn_sink, ids, 0.5)


if __name__ == "__main__":
    unittest.main()
