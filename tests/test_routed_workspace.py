"""Prefill admission must reserve large routed batches before cache growth."""

from types import SimpleNamespace
from unittest.mock import Mock
import unittest
from ds41_routed_workspace import routed_ffn_workspace, runtime_routed_workspace
from ds41_memory_controller import MemoryController


class RoutedWorkspaceTests(unittest.TestCase):
    def runtime(self, rows):
        return SimpleNamespace(
            pool=SimpleNamespace(routed_wmma=object(), routed_chunk_rows=rows),
            args=SimpleNamespace(
                max_seq_len=65536, dim=5120, moe_inter_dim=2304, n_activated_experts=6
            ),
            _contexts=SimpleNamespace(bytes_per_context=123456),
        )

    def test_large_batch_requires_more_than_old_reserve(self):
        small = runtime_routed_workspace(self.runtime(8192))
        large = runtime_routed_workspace(self.runtime(32768))
        self.assertLess(small, 2 << 30)
        self.assertGreater(large, 3 << 30)
        self.assertLess(large, 5 << 30)
        self.assertGreater(large, small)

    def test_admission_passes_extra_workspace_to_pressure_policy(self):
        controller = MemoryController.__new__(MemoryController)
        controller.runtime = self.runtime(32768)
        controller.workspace_reserve = 2 << 30
        controller.tick = Mock(return_value={"decision": {"allow_admission": True}})
        controller.admit()
        expected = (
            controller.runtime._contexts.bytes_per_context
            + runtime_routed_workspace(controller.runtime)
        )
        controller.tick.assert_called_once_with(upcoming=expected, force=True)

    def test_engram_raw_prefetch_is_reserved_in_addition_to_gpu_workspace(self):
        controller = MemoryController.__new__(MemoryController)
        controller.runtime = self.runtime(32768)
        controller.runtime.engram_prefetch = SimpleNamespace(budget=512 << 20)
        controller.workspace_reserve = 2 << 30
        controller.tick = Mock(return_value={"decision": {"allow_admission": True}})
        controller.admit()
        expected = (
            controller.runtime._contexts.bytes_per_context
            + runtime_routed_workspace(controller.runtime)
            + (512 << 20)
        )
        controller.tick.assert_called_once_with(upcoming=expected, force=True)

    def test_disabled_path_retains_existing_reservation(self):
        runtime = self.runtime(8192)
        runtime.pool.routed_wmma = None
        self.assertEqual(runtime_routed_workspace(runtime), 0)
        controller = MemoryController.__new__(MemoryController)
        controller.runtime, controller.workspace_reserve = runtime, 2 << 30
        controller.tick = Mock(return_value={"decision": {"allow_admission": True}})
        controller.admit()
        controller.tick.assert_called_once_with(upcoming=(2 << 30) + 123456, force=True)

    def test_invalid_and_unindexable_geometry_rejected(self):
        for rows, dim, inter, topk in (
            (0, 5120, 2304, 6),
            (65537, 5120, 2304, 6),
            (32768, 5120, 8192, 32),
            (5, 0, 128, 6),
        ):
            with self.assertRaises(ValueError):
                routed_ffn_workspace(rows, dim, inter, topk)
        with self.assertRaises(ValueError):
            routed_ffn_workspace(5, 128, 128, 3, context_rows=4)


if __name__ == "__main__":
    unittest.main()
