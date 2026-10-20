"""CPU clean-state, shared-cache lifetime and atomic replacement checks."""

from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch
import torch
from ds41_dense import GroupedOutputProjection
from ds41_model import TargetRuntime
from ds41_checkpoint import NativeLinear


class GroupedDecodeSelectionTests(unittest.TestCase):
    def test_routed_decode_selection_forwards_at_clean_boundary(self):
        r, _ = self.runtime()
        r.pool.enable_routed_wmma = Mock()
        r.enable_routed_wmma(chunk_rows=1024, small_batches=True, decode=False)
        r.pool.enable_routed_wmma.assert_called_once_with(
            chunk_rows=1024,
            small_batches=True,
            decode=False,
            small_gemv=False,
            fp4_decode="scalar",
            stream_groups=0,
        )
        r.position = 1
        with self.assertRaises(RuntimeError):
            r.enable_routed_wmma(decode=True)
        self.assertEqual(r.pool.enable_routed_wmma.call_count, 1)

    def test_streamed_selection_is_bounded_and_part_of_execution_identity(self):
        r, _ = self.runtime()
        r.pool.enable_routed_wmma = Mock()
        with self.assertRaises(ValueError):
            r.enable_routed_wmma(stream_groups=33)
        r.pool.enable_routed_wmma.assert_not_called()
        r.enable_routed_wmma(stream_groups=8)
        self.assertEqual(r.pool.ops.routed_execution_identity["stream_groups"], 8)
        r.position = 1
        with self.assertRaises(RuntimeError):
            r.enable_routed_wmma(stream_groups=0)
        self.assertEqual(r.pool.enable_routed_wmma.call_count, 1)

    def test_dense_binding_shares_cache_and_detaches_selectively(self):
        r, children = self.runtime()
        r.model = torch.nn.Module()
        r.model.output_groups = torch.nn.ModuleList(children)
        r.model.attn = torch.nn.Module()
        for name in ("wq_a", "wq_b", "wo_b", "wkv", "unrelated"):
            setattr(
                r.model.attn,
                name,
                NativeLinear(
                    torch.empty(32, 64),
                    torch.empty(1, 2, dtype=torch.uint8),
                    8,
                    Mock(),
                    "cpu binding test",
                ),
            )
        r.model.attn.indexer = torch.nn.Module()
        r.model.attn.indexer.wq_b = NativeLinear(
            torch.empty(32, 64),
            torch.empty(1, 2, dtype=torch.uint8),
            8,
            Mock(),
            "indexer exclusion",
        )
        cache = SimpleNamespace(mode="autotune", set_budget=Mock(), close=Mock())
        with patch("ds41_grouped_decode.GroupedDecode", return_value=cache), patch(
            "torch.cuda.current_stream"
        ):
            r.set_grouped_decode_budget(1 << 20, dense=True)
            self.assertTrue(all(child.decode_executor is cache for child in children))
            for name in ("wq_a", "wq_b", "wo_b"):
                self.assertIs(getattr(r.model.attn, name).decode_executor, cache)
            self.assertIsNone(r.model.attn.wkv.decode_executor)
            self.assertIsNone(r.model.attn.unrelated.decode_executor)
            self.assertIsNone(r.model.attn.indexer.wq_b.decode_executor)
            self.assertEqual(
                r.pool.ops.grouped_decode_identity["dense_projections"],
                ["wq_a", "wq_b", "wo_b"],
            )
            r.set_grouped_decode_budget(1 << 20)
            self.assertTrue(all(child.decode_executor is cache for child in children))
            self.assertTrue(
                all(
                    child.decode_executor is None
                    for child in r.model.attn.modules()
                    if isinstance(child, NativeLinear)
                )
            )
            r.set_grouped_decode_budget(0)
            cache.close.assert_called_once()
        with self.assertRaises(ValueError):
            r.set_grouped_decode_budget(1 << 20, dense=True, mode="bmm")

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
