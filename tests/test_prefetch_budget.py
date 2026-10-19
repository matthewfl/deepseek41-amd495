"""Optional lookahead may not exhaust the native demand-read reservation."""

from types import SimpleNamespace
from unittest.mock import Mock
import threading
import unittest
from ds41_gpu_experts import GpuExpertPool
from ds41_model import TargetRuntime


class PrefetchBudgetTests(unittest.TestCase):
    def pool(self):
        pool = GpuExpertPool.__new__(GpuExpertPool)
        pool._lock = threading.RLock()
        pool._closed = False
        pool.prefetch_enabled = True
        pool.prefetch_window = 32
        pool.prefetch_budget_skips = 0
        pool._versions = {}
        pool._pending = {}
        pool._bytes = lambda key: 60
        pool.cpu = SimpleNamespace(
            stats=lambda: {"budget_bytes": 150},
            request=Mock(side_effect=lambda key: object()),
        )
        return pool

    def test_runtime_rejects_bad_io_limits_before_loading(self):
        for options in (
            dict(expert_io_workers=0),
            dict(expert_io_workers=33),
            dict(expert_prefetch_limit=33),
        ):
            with self.assertRaisesRegex(ValueError, "expert IO workers"):
                TargetRuntime(None, **options)

    def test_window_is_bounded_by_bytes(self):
        pool = self.pool()
        pool.prefetch([("main", 0, e) for e in range(32)])
        self.assertEqual(len(pool._pending), 2)
        self.assertEqual(pool.cpu.request.call_count, 2)
        self.assertEqual(pool.prefetch_budget_skips, 1)

    def test_pending_counts_and_resident_gpu_hits_do_not_reserve_again(self):
        pool = self.pool()
        pool._pending[("main", 0, 0)] = object()
        pool._versions[("main", 0, 1)] = object()
        pool.prefetch([("main", 0, e) for e in range(4)])
        self.assertEqual(set(pool._pending), {("main", 0, 0), ("main", 0, 2)})
        pool.cpu.request.assert_called_once_with(("main", 0, 2))

    def test_repeated_keys_do_not_charge_or_request_twice(self):
        pool = self.pool()
        pool.prefetch([("main", 0, 0), ("main", 0, 0), ("main", 0, 1)])
        self.assertEqual(len(pool._pending), 2)
        self.assertEqual(pool.cpu.request.call_count, 2)
        self.assertEqual(pool.prefetch_budget_skips, 0)

    def test_capacity_failure_stops_optional_lookahead(self):
        pool = self.pool()
        pool.cpu.request.side_effect = RuntimeError(
            "expert cache budget is pinned or reserved"
        )
        pool.prefetch([("main", 0, 0)])
        self.assertEqual(pool._pending, {})
        self.assertEqual(pool.prefetch_budget_skips, 1)

    def test_source_failure_is_not_swallowed(self):
        pool = self.pool()
        pool.cpu.request.side_effect = RuntimeError("checkpoint SHA mismatch")
        with self.assertRaisesRegex(RuntimeError, "SHA mismatch"):
            pool.prefetch([("main", 0, 0)])
        self.assertEqual(pool._pending, {})


if __name__ == "__main__":
    unittest.main()
