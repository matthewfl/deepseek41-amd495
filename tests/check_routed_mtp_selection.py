"""Reject the demonstrated inconsistent GEMV/WMMA verifier combination."""

from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import torch
from ds41_speculation import verify_batched_greedy, verify_greedy


class RoutedMTPSelectionTests(unittest.TestCase):
    def runtime(self, gemv):
        return SimpleNamespace(
            position=4,
            args=SimpleNamespace(
                dspark_block_size=5, max_seq_len=32, dim=2, dspark_target_layer_ids=(0,)
            ),
            pool=SimpleNamespace(routed_wmma=object(), routed_gemv=gemv),
            begin_transaction=Mock(side_effect=RuntimeError("admitted policy")),
        )

    def call(self, function, runtime):
        return function(
            runtime,
            torch.tensor([0]),
            torch.zeros(1, 1, 2, dtype=torch.bfloat16),
            torch.zeros(1, 6, dtype=torch.int64),
            max_tokens=5,
            eos_id=99,
        )

    def test_mixed_profile_rejects_before_transaction(self):
        runtime = self.runtime(object())
        with self.assertRaisesRegex(ValueError, "uniform expert path"):
            self.call(verify_batched_greedy, runtime)
        runtime.begin_transaction.assert_not_called()

    def test_consistent_and_legacy_profiles_reach_transaction(self):
        for legacy in (False, True):
            runtime = self.runtime(None)
            if legacy:
                runtime.pool = None
            with self.assertRaisesRegex(RuntimeError, "admitted policy"):
                self.call(verify_batched_greedy, runtime)
            runtime.begin_transaction.assert_called_once()

    def test_small_gemv_profile_reaches_transaction(self):
        runtime = self.runtime(object())
        runtime.pool.routed_small_gemv = True
        with self.assertRaisesRegex(RuntimeError, "admitted policy"):
            self.call(verify_batched_greedy, runtime)
        runtime.begin_transaction.assert_called_once()

    def test_small_gemv_rejects_oversized_verification(self):
        runtime = self.runtime(object())
        runtime.pool.routed_small_gemv = True
        runtime.args.dspark_block_size = 17
        with self.assertRaisesRegex(ValueError, "uniform expert path"):
            verify_batched_greedy(
                runtime,
                torch.tensor([0]),
                torch.zeros(1, 1, 2, dtype=torch.bfloat16),
                torch.zeros(1, 18, dtype=torch.int64),
                max_tokens=17,
                eos_id=99,
            )
        runtime.begin_transaction.assert_not_called()

    def test_sequential_verifier_retains_gemv_support(self):
        with self.assertRaisesRegex(RuntimeError, "admitted policy"):
            self.call(verify_greedy, self.runtime(object()))


if __name__ == "__main__":
    unittest.main()
