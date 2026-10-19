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

        return types.SimpleNamespace(
            Block=Block,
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
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with attention_chunk(helpers, 5):
                outer = helpers.Block.hc_mixes
                with self.assertRaisesRegex(RuntimeError, "nested"):
                    with attention_chunk(helpers, 2):
                        self.fail("nested entry should fail")
                self.assertIs(helpers.Block.hc_mixes, outer)
                raise RuntimeError("injected")
        self.assertIs(helpers.Block.hc_mixes, original)
        self.assertFalse(hasattr(helpers, "_ds41_chunk_states"))


if __name__ == "__main__":
    unittest.main()
