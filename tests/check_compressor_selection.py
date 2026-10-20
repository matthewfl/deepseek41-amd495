"""CPU runtime binding/rollback guards for fixed compressor projection."""

import threading
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import unittest
import torch
from ds41_dense import Bf16Dense
from ds41_compressor import FixedCompressor
from ds41_model import TargetRuntime


class Compressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.compress_ratio = 2
        self.wkv = Bf16Dense(torch.zeros(32, 128, dtype=torch.bfloat16), ops=NS())
        self.wgate = Bf16Dense(torch.zeros(32, 128, dtype=torch.bfloat16), ops=NS())
        self.norm = torch.nn.Identity()
        self.register_buffer("kv_state", torch.zeros(1, 2, 32))
        self.register_buffer("score_state", torch.full((1, 2, 32), -torch.inf))


class Checks(unittest.TestCase):
    def runtime(self):
        r = TargetRuntime.__new__(TargetRuntime)
        r._call_lock = threading.RLock()
        r._check_context = lambda: None
        r.position = 0
        r._failed = False
        r._transactions = {}
        r._contexts = NS(
            saved={}, contexts={0: NS(position=0, failed=False, draft_position=0)}
        )
        r.compiled_math_enabled = False
        r.device = 0
        r.pool = NS(ops=NS())
        r.helpers = NS(Compressor=Compressor)
        r.model = torch.nn.Module()
        r.model.layer = torch.nn.Module()
        r.model.layer.compressor = Compressor()
        return r

    def projection(self):
        return NS(mode="bf16_triton", prepare=Mock(), identity={"mode": "test"})

    def test_bind_prepare_failure_disable_keep_buffer_owner(self):
        r = self.runtime()
        base = r.model.layer.compressor
        buffer = base.kv_state
        op = self.projection()
        with patch(
            "torch.cuda.current_stream", return_value=NS(synchronize=lambda: None)
        ), patch("ds41_f32_projection.FixedF32Projection", return_value=op):
            r.set_compressor_projection(True)
            bound = r.model.layer.compressor
            self.assertIsInstance(bound, FixedCompressor)
            self.assertIs(bound.base, base)
            self.assertIs(bound.base.kv_state, buffer)
            op.prepare.assert_called_once()
            identity = r.pool.ops.compressor_projection_identity
            bad = self.projection()
            bad.prepare.side_effect = RuntimeError("compile")
            with patch("ds41_f32_projection.FixedF32Projection", return_value=bad):
                with self.assertRaises(RuntimeError):
                    r.set_compressor_projection(True)
            self.assertIs(r.model.layer.compressor, bound)
            self.assertIs(r.pool.ops.compressor_projection_identity, identity)
            with self.assertRaises(RuntimeError):
                r.set_compiled_math(True)
            r.set_compressor_projection(False)
            self.assertIs(r.model.layer.compressor, base)
            self.assertIs(base.kv_state, buffer)
            self.assertIsNone(r.pool.ops.compressor_projection_identity)

    def test_bad_storage_rejected_without_preparation(self):
        r = self.runtime()
        r.model.layer.compressor.wkv.weight = (
            r.model.layer.compressor.wkv.weight.float()
        )
        op = self.projection()
        with patch(
            "torch.cuda.current_stream", return_value=NS(synchronize=lambda: None)
        ), patch("ds41_f32_projection.FixedF32Projection", return_value=op):
            with self.assertRaises(ValueError):
                r.set_compressor_projection(True)
        op.prepare.assert_not_called()
        self.assertIsInstance(r.model.layer.compressor, Compressor)

    def test_dirty_and_compiled_guards(self):
        for field in ("position", "failed", "draft_position"):
            r = self.runtime()
            setattr(r._contexts.contexts[0], field, 1)
            with self.assertRaises(RuntimeError):
                r.set_compressor_projection(True)
        r = self.runtime()
        r._contexts.saved["x"] = 1
        with self.assertRaises(RuntimeError):
            r.set_compressor_projection(True)
        r = self.runtime()
        r.compiled_math_enabled = True
        with self.assertRaises(RuntimeError):
            r.set_compressor_projection(True)
        with self.assertRaises(ValueError):
            r.set_compressor_projection(1)


if __name__ == "__main__":
    unittest.main()
