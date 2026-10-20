"""CPU selection/lifecycle checks; real kernel numerics are tested separately."""

import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import unittest
import torch
from ds41_attention import FusedSparseAttention
from ds41_model import TargetRuntime


class Checks(unittest.TestCase):
    def backend(self):
        self.old = Mock(return_value="old")
        self.new = Mock(return_value="new")
        self.compiled = NS(get_kernel_source=lambda: "generated")
        with patch("torch.cuda.current_device", return_value=0), patch(
            "torch.cuda.get_device_properties",
            return_value=NS(gcnArchName="gfx1151", warp_size=32),
        ), patch.dict(sys.modules, {"ds41_attention_kernel": NS(sparse_attn=self.old)}):
            return FusedSparseAttention()

    def configure(self, b, enabled=True):
        with patch.dict(
            sys.modules,
            {
                "ds41_attention_full_output": NS(
                    build_full_output=lambda *a: self.compiled, sparse_attn=self.new
                )
            },
        ):
            b.set_score_reuse(enabled, scale=0.125)

    def args(self, rows=2048, batch=1, heads=64, keys=98304, topk=640):
        device = NS(type="cuda")

        def t(shape, dtype):
            return NS(
                shape=shape,
                ndim=len(shape),
                dtype=dtype,
                device=device,
                is_contiguous=lambda: True,
            )

        return (
            t((batch, rows, heads, 512), torch.bfloat16),
            t((batch, keys, 512), torch.bfloat16),
            t((heads,), torch.float32),
            t((batch, rows, topk), torch.int32),
            0.125,
        )

    def test_prefill_dispatch_and_original_other_geometries(self):
        b = self.backend()
        self.assertEqual(b(*self.args()), "old")
        self.configure(b)
        self.assertEqual(b(*self.args()), "new")
        for kw in (
            {"rows": 5},
            {"rows": 8193},
            {"batch": 2},
            {"heads": 32},
            {"keys": 98305},
            {"topk": 129},
        ):
            self.assertEqual(b(*self.args(**kw)), "old")
        args = list(self.args())
        args[-1] = 0.25
        self.assertEqual(b(*args), "old")
        self.assertEqual(b.score_reuse_calls, 1)
        self.configure(b, False)
        self.assertEqual(b(*self.args()), "old")
        self.assertNotIn("score_reuse", b.identity)

    def test_preparation_failure_is_atomic(self):
        b = self.backend()
        self.configure(b)
        prior = b.identity.copy()
        prior_fn = b.prefill_function
        with patch.dict(
            sys.modules,
            {
                "ds41_attention_full_output": NS(
                    build_full_output=Mock(side_effect=RuntimeError("compile")),
                    sparse_attn=self.new,
                )
            },
        ):
            with self.assertRaises(RuntimeError):
                b.set_score_reuse(True, scale=0.25)
        self.assertEqual(b.identity, prior)
        self.assertIs(b.prefill_function, prior_fn)

    def runtime(self):
        r = TargetRuntime.__new__(TargetRuntime)
        r._call_lock = threading.RLock()
        r._check_context = lambda: None
        r.position = 0
        r._failed = False
        r._transactions = {}
        r._contexts = NS(saved={}, contexts={0: NS(position=0, failed=False)})
        r.compiled_math_enabled = False
        r.device = 0
        r.fused_attention = self.backend()
        r.model = NS(layers=[NS(attn=NS(base=NS(softmax_scale=0.125)))])
        r.pool = NS(ops=NS())
        return r

    def test_runtime_binding_and_provenance(self):
        r = self.runtime()
        with patch(
            "torch.cuda.current_stream", return_value=NS(synchronize=lambda: None)
        ), patch.dict(
            sys.modules,
            {
                "ds41_attention_full_output": NS(
                    build_full_output=lambda *a: self.compiled, sparse_attn=self.new
                )
            },
        ):
            r.set_attention_score_reuse(True)
            self.assertEqual(r.pool.ops.attention_score_reuse_identity["scale"], 0.125)
            with self.assertRaises(RuntimeError):
                r.set_compiled_math(True)
            r.set_attention_score_reuse(False)
            self.assertIsNone(r.pool.ops.attention_score_reuse_identity)

    def test_dirty_context_and_nonboolean_rejected_before_prepare(self):
        for field in ("position", "_failed", "_transactions"):
            r = self.runtime()
            setattr(r, field, 1)
            with self.assertRaises(RuntimeError):
                r.set_attention_score_reuse(True)
        r = self.runtime()
        r._contexts.contexts[0].position = 1
        with self.assertRaises(RuntimeError):
            r.set_attention_score_reuse(True)
        r = self.runtime()
        r._contexts.contexts[0].draft_position = 1
        with self.assertRaises(RuntimeError):
            r.set_attention_score_reuse(True)
        with self.assertRaises(ValueError):
            r.set_attention_score_reuse(1)


if __name__ == "__main__":
    unittest.main()
