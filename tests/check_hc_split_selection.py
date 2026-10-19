"""CPU guards/atomic publication for the native HC split adapter."""

import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from ds41_model import TargetRuntime


class HCSplitSelectionTests(unittest.TestCase):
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
        r.ordered_hc_enabled = True
        r.deterministic_math = False
        r.args = SimpleNamespace(hc_mult=4)
        r.hc_split = None
        r.native_hc_split_enabled = False
        r.pool = SimpleNamespace(ops=object())
        r.model = SimpleNamespace(
            layers=[SimpleNamespace(), SimpleNamespace()], mtp=[SimpleNamespace()]
        )
        return r

    def test_bind_shared_backend_to_main_and_draft_and_restore(self):
        r = self.runtime()
        backend = object()
        with patch(
            "ds41_hc_split.NativeHCSplit", return_value=backend
        ) as factory, patch("torch.cuda.current_stream"):
            r.set_native_hc_split(True)
            r.set_native_hc_split(True)
            self.assertEqual(factory.call_count, 1)
            self.assertTrue(
                all(b._native_hc_split is backend for b in r.model.layers + r.model.mtp)
            )
            r.set_native_hc_split(False)
            self.assertTrue(
                all(b._native_hc_split is None for b in r.model.layers + r.model.mtp)
            )

    def test_failed_backend_never_changes_blocks(self):
        r = self.runtime()
        with patch(
            "ds41_hc_split.NativeHCSplit", side_effect=RuntimeError("unavailable")
        ), patch("torch.cuda.current_stream"):
            with self.assertRaises(RuntimeError):
                r.set_native_hc_split(True)
        self.assertIsNone(r.hc_split)
        self.assertFalse(
            any(hasattr(b, "_native_hc_split") for b in r.model.layers + r.model.mtp)
        )

    def test_live_contexts_and_incompatible_math_reject(self):
        for field in (
            "position",
            "failed",
            "transaction",
            "saved",
            "other_context",
            "compiled",
            "unordered",
            "hc",
        ):
            r = self.runtime()
            if field == "position":
                r.position = 1
            elif field == "failed":
                r._failed = True
            elif field == "transaction":
                r._transactions[0] = object()
            elif field == "saved":
                r._contexts.saved[1] = object()
            elif field == "other_context":
                r._contexts.contexts[1] = SimpleNamespace(position=1, failed=False)
            elif field == "compiled":
                r.compiled_math_enabled = True
            elif field == "unordered":
                r.ordered_hc_enabled = False
            elif field == "hc":
                r.args.hc_mult = 2
            with self.assertRaises(RuntimeError):
                r.set_native_hc_split(True)
            self.assertIsNone(r.hc_split)

    def test_compiled_math_cannot_bypass_active_native_split(self):
        r = self.runtime()
        r.native_hc_split_enabled = True
        with self.assertRaisesRegex(RuntimeError, "disable native HC split"):
            r.set_compiled_math(False)


if __name__ == "__main__":
    unittest.main()
