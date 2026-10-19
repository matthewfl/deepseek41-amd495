"""CPU selection/lifetime guards for fused index scoring."""

import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from ds41_model import TargetRuntime


class ScoreSelectionTests(unittest.TestCase):
    def runtime(self):
        r = TargetRuntime.__new__(TargetRuntime)
        r._call_lock = threading.RLock()
        r._check_context = lambda: None
        r.device = 0
        r.position = 0
        r._failed = False
        r._transactions = {}
        r._contexts = SimpleNamespace(
            saved={}, contexts={0: SimpleNamespace(position=0, failed=False)}
        )
        r.compiled_math_enabled = False
        r.args = SimpleNamespace(index_head_dim=128)
        r.index_score_backend = None
        r.fused_index_scores = False
        r.pool = SimpleNamespace(ops=object())
        r.query_indexers = [
            SimpleNamespace(score_backend=None),
            SimpleNamespace(score_backend=None),
        ]
        return r

    def test_shared_backend_switch_and_failure_atomicity(self):
        r = self.runtime()
        backend = object()
        with patch(
            "ds41_indexer_score.FusedIndexerScore", return_value=backend
        ) as factory, patch("torch.cuda.current_stream"):
            r.set_fused_index_scores(True)
            r.set_fused_index_scores(True)
            self.assertEqual(factory.call_count, 1)
            self.assertTrue(all(s.score_backend is backend for s in r.query_indexers))
            r.set_fused_index_scores(False)
            self.assertTrue(all(s.score_backend is None for s in r.query_indexers))
        r = self.runtime()
        with patch(
            "ds41_indexer_score.FusedIndexerScore", side_effect=RuntimeError("missing")
        ), patch("torch.cuda.current_stream"):
            with self.assertRaises(RuntimeError):
                r.set_fused_index_scores(True)
        self.assertTrue(all(s.score_backend is None for s in r.query_indexers))
        self.assertIsNone(r.index_score_backend)

    def test_live_state_or_incompatible_geometry_reject_before_mutation(self):
        for field in (
            "position",
            "failed",
            "saved",
            "transaction",
            "other_context",
            "compiled",
            "geometry",
            "unbounded",
        ):
            r = self.runtime()
            if field == "position":
                r.position = 1
            elif field == "failed":
                r._failed = True
            elif field == "saved":
                r._contexts.saved[1] = object()
            elif field == "transaction":
                r._transactions[1] = object()
            elif field == "other_context":
                r._contexts.contexts[1] = SimpleNamespace(position=1, failed=False)
            elif field == "compiled":
                r.compiled_math_enabled = True
            elif field == "geometry":
                r.args.index_head_dim = 32
            elif field == "unbounded":
                r.query_indexers = []
            with self.assertRaises(RuntimeError):
                r.set_fused_index_scores(True)
            self.assertIsNone(r.index_score_backend)

    def test_compiled_control_cannot_bypass_fused_indexer(self):
        r = self.runtime()
        r.fused_index_scores = True
        with self.assertRaisesRegex(RuntimeError, "disable fused index scores"):
            r.set_compiled_math(False)


if __name__ == "__main__":
    unittest.main()
