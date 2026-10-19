"""Chunk-local global bridge state must unwind even on a model error."""

import types
import unittest
import torch
from ds41_model import attention_chunk


class ChunkStateTests(unittest.TestCase):
    def helper(self):
        class Block:
            def hc_mixes(self, x, factor):
                return x * factor, x + factor, x - factor

        class Engram:
            def __init__(self):
                self.rows = []

            def forward(self, x, hash_ids, token_mask=None):
                self.rows.append(x.shape[1])
                delta = (
                    hash_ids
                    if token_mask is None
                    else hash_ids * token_mask.unsqueeze(-1)
                )
                return x + delta

        return types.SimpleNamespace(
            Block=Block,
            Engram=Engram,
            SharedAttentionRuntime=types.SimpleNamespace,
            shared_attn=types.SimpleNamespace(),
        )

    def test_row_arithmetic_and_cleanup(self):
        helpers = self.helper()
        original = helpers.Block.hc_mixes
        x = torch.arange(15).reshape(1, 5, 3)
        expected = original(helpers.Block(), x, 2)
        with attention_chunk(helpers, 5):
            self.assertEqual(len(helpers._ds41_chunk_states), 5)
            self.assertEqual(len({id(s) for s in helpers._ds41_chunk_states}), 5)
            actual = helpers.Block().hc_mixes(x, 2)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))
        self.assertIs(helpers.Block.hc_mixes, original)
        self.assertFalse(hasattr(helpers, "_ds41_chunk_states"))

    def test_exception_and_nested_guard_restore(self):
        helpers = self.helper()
        original = helpers.Block.hc_mixes
        original_engram = helpers.Engram.forward
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with attention_chunk(helpers, 5):
                outer = helpers.Block.hc_mixes
                with self.assertRaisesRegex(RuntimeError, "nested"):
                    with attention_chunk(helpers, 2):
                        self.fail("nested entry should fail")
                self.assertIs(helpers.Block.hc_mixes, outer)
                raise RuntimeError("injected")
        self.assertIs(helpers.Block.hc_mixes, original)
        self.assertIs(helpers.Engram.forward, original_engram)
        self.assertFalse(hasattr(helpers, "_ds41_chunk_states"))

    def test_engram_rows_masks_and_restoration(self):
        helpers = self.helper()
        original = helpers.Engram.forward
        module = helpers.Engram()
        x = torch.arange(15).reshape(1, 5, 3)
        hashes = torch.ones_like(x)
        mask = torch.tensor([[True, False, True, False, True]])
        expected = original(module, x, hashes, mask)
        module.rows.clear()
        with attention_chunk(helpers, 5):
            actual = module.forward(x, hashes, mask)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(module.rows, [1] * 5)
        self.assertIs(helpers.Engram.forward, original)


if __name__ == "__main__":
    unittest.main()
