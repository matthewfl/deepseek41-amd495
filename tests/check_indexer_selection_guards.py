"""CPU-only atomic selection and request-state guards; math backend is mocked."""

import threading
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from ds41_model import TargetRuntime


class SelectionGuardTests(unittest.TestCase):
    def runtime(self):
        runtime = TargetRuntime.__new__(TargetRuntime)
        runtime._call_lock = threading.RLock()
        runtime._check_context = lambda: None
        runtime.device = 0
        runtime.position = 0
        runtime._failed = False
        runtime._transactions = {}
        runtime._contexts = SimpleNamespace(
            saved={}, contexts={0: SimpleNamespace(position=0, failed=False)}
        )
        runtime.compiled_math_enabled = False
        runtime.query_indexers = [
            SimpleNamespace(selector=None),
            SimpleNamespace(selector=None),
        ]
        runtime.index_selector = None
        runtime.stable_index_ties = False
        return runtime

    def test_enable_disable_reuses_one_selector_for_all_indexers(self):
        runtime = self.runtime()
        selector = object()
        with patch(
            "ds41_index_topk.StableIndexTopK", return_value=selector
        ) as factory, patch("torch.cuda.current_stream"):
            runtime.set_stable_index_ties(True)
            runtime.set_stable_index_ties(True)
            self.assertEqual(factory.call_count, 1)
            self.assertTrue(all(s.selector is selector for s in runtime.query_indexers))
            runtime.set_stable_index_ties(False)
            self.assertTrue(all(s.selector is None for s in runtime.query_indexers))
            self.assertFalse(runtime.stable_index_ties)

    def test_failed_creation_publishes_no_selector(self):
        runtime = self.runtime()
        with patch(
            "ds41_index_topk.StableIndexTopK", side_effect=RuntimeError("unavailable")
        ), patch("torch.cuda.current_stream"):
            with self.assertRaises(RuntimeError):
                runtime.set_stable_index_ties(True)
        self.assertIsNone(runtime.index_selector)
        self.assertTrue(all(s.selector is None for s in runtime.query_indexers))

    def test_live_requests_saved_views_and_unsupported_control_reject(self):
        for field in (
            "position",
            "failed",
            "inactive",
            "transaction",
            "saved",
            "compiled",
            "unbounded",
        ):
            runtime = self.runtime()
            if field == "position":
                runtime.position = 1
            if field == "failed":
                runtime._failed = True
            if field == "inactive":
                runtime._contexts.contexts[1] = SimpleNamespace(
                    position=1, failed=False
                )
            if field == "transaction":
                runtime._transactions[0] = object()
            if field == "saved":
                runtime._contexts.saved[1] = object()
            if field == "compiled":
                runtime.compiled_math_enabled = True
            if field == "unbounded":
                runtime.query_indexers = []
            with self.assertRaises(RuntimeError):
                runtime.set_stable_index_ties(True)
            self.assertIsNone(runtime.index_selector)

    def test_compiled_region_restore_cannot_bypass_selector_contract(self):
        runtime = self.runtime()
        runtime.stable_index_ties = True
        for enabled in (False, True):
            with self.assertRaisesRegex(RuntimeError, "disable stable index ties"):
                runtime.set_compiled_math(enabled)

    def test_constructor_rejects_invalid_mode_before_checkpoint_or_gpu(self):
        for options in (dict(stable_index_ties=1), dict(stable_index_ties=True)):
            with self.assertRaises(ValueError):
                TargetRuntime("not-a-checkpoint", **options)


if __name__ == "__main__":
    unittest.main()
