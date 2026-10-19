"""CPU-only runtime selection/lifetime guards; not compiled GPU math qualification."""

import threading
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
from ds41_compiled import hc_pre, hc_post
from ds41_model import TargetRuntime


class SelectionTests(unittest.TestCase):
    def runtime(self):
        class Block:
            def hc_pre(self, x, weights):
                return hc_pre(x, weights)

            def hc_post(self, x, residual, weights, comb):
                return hc_post(x, residual, weights, comb)

            def hc_mixes(self, *args):
                return "unchanged mixes"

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
        runtime.fused_hc = None
        runtime.fused_hc_enabled = False
        runtime.helpers = SimpleNamespace(Block=Block)
        runtime._eager_math = {
            (Block, name): getattr(Block, name)
            for name in ("hc_pre", "hc_post", "hc_mixes")
        }
        return runtime

    def test_opt_in_routes_only_pre_post_and_restores_originals(self):
        runtime = self.runtime()
        block = runtime.helpers.Block()
        backend = SimpleNamespace(pre=hc_pre, post=hc_post)
        original = dict(runtime._eager_math)
        with patch("ds41_hc_fused.FusedHC", return_value=backend) as factory, patch(
            "torch.cuda.current_stream"
        ) as stream:
            runtime.set_fused_hc(True)
            runtime.set_fused_hc(True)
            self.assertEqual(factory.call_count, 1)
            x = torch.randn(1, 3, 2, 8, dtype=torch.bfloat16)
            pre = torch.randn(1, 3, 2)
            value = torch.randn(1, 3, 8, dtype=torch.bfloat16)
            comb = torch.randn(1, 3, 2, 2)
            self.assertTrue(torch.equal(block.hc_pre(x, pre), hc_pre(x, pre)))
            self.assertTrue(
                torch.equal(
                    block.hc_post(value, x, pre, comb), hc_post(value, x, pre, comb)
                )
            )
            self.assertEqual(block.hc_mixes(), "unchanged mixes")
            runtime.set_fused_hc(False)
            self.assertEqual(stream.return_value.synchronize.call_count, 3)
        self.assertFalse(runtime.fused_hc_enabled)
        for key, method in original.items():
            self.assertIs(getattr(*key), method)

    def test_dirty_context_or_compiled_regions_reject_before_mutation(self):
        for field in (
            "position",
            "failed",
            "transaction",
            "saved",
            "inactive",
            "compiled",
        ):
            runtime = self.runtime()
            if field == "position":
                runtime.position = 1
            if field == "failed":
                runtime._failed = True
            if field == "transaction":
                runtime._transactions[0] = object()
            if field == "saved":
                runtime._contexts.saved[1] = object()
            if field == "inactive":
                runtime._contexts.contexts[1] = SimpleNamespace(
                    position=1, failed=False
                )
            if field == "compiled":
                runtime.compiled_math_enabled = True
            for enabled in (False, True):
                with self.assertRaises(RuntimeError):
                    runtime.set_fused_hc(enabled)
            self.assertIsNone(runtime.fused_hc)
            self.assertFalse(runtime.fused_hc_enabled)

    def test_failed_backend_construction_publishes_neither_method(self):
        runtime = self.runtime()
        original = dict(runtime._eager_math)
        with patch(
            "ds41_hc_fused.FusedHC", side_effect=RuntimeError("compile unavailable")
        ), patch("torch.cuda.current_stream"):
            with self.assertRaisesRegex(RuntimeError, "compile unavailable"):
                runtime.set_fused_hc(True)
        self.assertIsNone(runtime.fused_hc)
        self.assertFalse(runtime.fused_hc_enabled)
        for key, method in original.items():
            self.assertIs(getattr(*key), method)

    def test_compiled_math_cannot_silently_restore_over_fused_methods(self):
        runtime = self.runtime()
        runtime.fused_hc_enabled = True
        for enabled in (False, True):
            with self.assertRaisesRegex(RuntimeError, "disable fused HC"):
                runtime.set_compiled_math(enabled)

    def test_constructor_rejects_invalid_selection_before_gpu_or_checkpoint(self):
        for options in (dict(fused_hc=1), dict(fused_hc=True, compiled_math=True)):
            with self.assertRaisesRegex(ValueError, "fused HC"):
                TargetRuntime("not-a-checkpoint", **options)


if __name__ == "__main__":
    unittest.main()
