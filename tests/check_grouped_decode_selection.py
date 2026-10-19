"""CPU clean-state, shared-cache lifetime and atomic replacement checks."""

from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch
import torch
from ds41_dense import GroupedOutputProjection
from ds41_model import TargetRuntime


class GroupedDecodeSelectionTests(unittest.TestCase):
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
        r.grouped_decode = None
        r.pool = SimpleNamespace(ops=SimpleNamespace())
        children = []
        for _ in range(2):
            child = GroupedOutputProjection.__new__(GroupedOutputProjection)
            torch.nn.Module.__init__(child)
            child.decode_executor = None
            children.append(child)
        r.model = SimpleNamespace(modules=lambda: iter(children))
        return r, children

    def test_shared_cache_resize_and_disable(self):
        r, children = self.runtime()
        cache = SimpleNamespace(mode="autotune", set_budget=Mock(), close=Mock())
        with patch(
            "ds41_grouped_decode.GroupedDecode", return_value=cache
        ) as factory, patch("torch.cuda.current_stream"):
            r.set_grouped_decode_budget(1 << 20)
            r.set_grouped_decode_budget(2 << 20)
            self.assertEqual(factory.call_count, 1)
            cache.set_budget.assert_called_once_with(2 << 20, reclaim=True)
            self.assertTrue(all(c.decode_executor is cache for c in children))
            r.set_grouped_decode_budget(0)
            self.assertTrue(all(c.decode_executor is None for c in children))
            cache.close.assert_called_once()
            self.assertIsNone(r.pool.ops.grouped_decode_identity)

    def test_failed_replacement_preserves_current_backend(self):
        r, children = self.runtime()
        old = SimpleNamespace(mode="bmm", close=Mock())
        r.grouped_decode = old
        for child in children:
            child.decode_executor = old
        with patch(
            "ds41_grouped_decode.GroupedDecode", side_effect=RuntimeError("unavailable")
        ), patch("torch.cuda.current_stream"):
            with self.assertRaises(RuntimeError):
                r.set_grouped_decode_budget(1 << 20)
        self.assertIs(r.grouped_decode, old)
        self.assertTrue(all(c.decode_executor is old for c in children))
        old.close.assert_not_called()

    def test_dirty_contexts_and_compiled_control_reject(self):
        for field in (
            "position",
            "failed",
            "saved",
            "transaction",
            "other",
            "compiled",
        ):
            r, children = self.runtime()
            if field == "position":
                r.position = 1
            elif field == "failed":
                r._failed = True
            elif field == "saved":
                r._contexts.saved[1] = object()
            elif field == "transaction":
                r._transactions[1] = object()
            elif field == "other":
                r._contexts.contexts[1] = SimpleNamespace(position=1, failed=False)
            elif field == "compiled":
                r.compiled_math_enabled = True
            with self.assertRaises(RuntimeError):
                r.set_grouped_decode_budget(1 << 20)
            self.assertTrue(all(c.decode_executor is None for c in children))
        r, _ = self.runtime()
        r.grouped_decode = object()
        with self.assertRaisesRegex(RuntimeError, "disable grouped decode"):
            r.set_compiled_math(False)


if __name__ == "__main__":
    unittest.main()
