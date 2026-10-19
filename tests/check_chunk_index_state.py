"""Chunk index shared-state restoration, publication and admission regressions."""

from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import torch
from ds41_chunk_index import BatchedChunkIndexer


class ChunkIndexStateTests(unittest.TestCase):
    def fixture(self):
        def state():
            return SimpleNamespace(
                index_k=None, compress_kv=None, topk_idxs=None, candidates=None
            )

        previous = state()
        helpers = SimpleNamespace(shared_attn=previous, SharedAttentionRuntime=state)
        keys, kv = torch.zeros(1, 16, 2), torch.zeros(1, 16, 4)
        states = [state(), state()]
        for row in states:
            row.index_k, row.compress_kv = keys, kv
        scorer = SimpleNamespace(
            continued=Mock(return_value=torch.tensor([[[128, 129], [129, 130]]]))
        )
        indexer = SimpleNamespace(
            forward=scorer,
            index_topk=2,
            freqs_cis=object(),
            uses_candidates=False,
            is_candidate_source=False,
            wq_b=SimpleNamespace(decode_executor=None),
        )
        base = SimpleNamespace(
            indexer=indexer,
            compress_ratio=1,
            is_index_source=True,
            is_kv_source=False,
            window_size=128,
        )
        return base, helpers, states, torch.zeros(1, 2, 4)

    def test_failure_restores_shared_state_and_does_not_publish(self):
        base, helpers, states, x = self.fixture()
        previous = helpers.shared_attn
        base.indexer.forward.continued.side_effect = RuntimeError(
            "injected index failure"
        )
        batcher = BatchedChunkIndexer()
        with self.assertRaisesRegex(RuntimeError, "injected index failure"):
            batcher.prepare(base, helpers, states, x, x, 10)
        self.assertIs(helpers.shared_attn, previous)
        self.assertTrue(all(state.topk_idxs is None for state in states))
        self.assertEqual(batcher.calls, 0)

    def test_success_publishes_rows_without_replacing_callers_shared_state(self):
        base, helpers, states, x = self.fixture()
        previous = helpers.shared_attn
        batcher = BatchedChunkIndexer()
        self.assertTrue(batcher.prepare(base, helpers, states, x, x, 10))
        self.assertIs(helpers.shared_attn, previous)
        for i, state in enumerate(states):
            self.assertTrue(
                torch.equal(
                    state.topk_idxs,
                    base.indexer.forward.continued.return_value[:, i : i + 1],
                )
            )
        self.assertEqual(batcher.rows, 2)

    def test_unshared_cache_and_unqualified_projection_fall_back(self):
        for reason in ("cache", "projection", "prefix"):
            base, helpers, states, x = self.fixture()
            if reason == "cache":
                states[1].index_k = states[0].index_k.clone()
            elif reason == "projection":
                base.indexer.wq_b.decode_executor = object()
            batcher = BatchedChunkIndexer()
            self.assertFalse(
                batcher.prepare(
                    base, helpers, states, x, x, 0 if reason == "prefix" else 10
                )
            )
            base.indexer.forward.continued.assert_not_called()
            self.assertTrue(all(state.topk_idxs is None for state in states))
            self.assertEqual(batcher.fallbacks, 1)


if __name__ == "__main__":
    unittest.main()
