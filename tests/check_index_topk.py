"""Unique priority ordering equals stable descending score sort; CPU only."""

import unittest
import torch
from ds41_index_topk import StableIndexTopK, priority_keys


class IndexTopKTests(unittest.TestCase):
    def test_ties_signed_zero_infinities_and_mixed_signs(self):
        values = torch.tensor(
            [[0.0, -0.0, 1.0, 1.0, -1.0, float("-inf"), float("inf"), -2.0, 1.0]],
            dtype=torch.bfloat16,
        )
        selector = StableIndexTopK(compiled=False)
        for k in (1, 3, 5, 9):
            expected = (
                values.argsort(dim=-1, descending=True, stable=True)[:, :k]
                .sort(-1)
                .values
            )
            actual = selector(values, k).sort(-1).values
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(selector.calls, 4)

    def test_all_non_nan_bf16_codes_follow_numeric_order(self):
        codes = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        values = codes.view(torch.bfloat16)
        values = values[~torch.isnan(values)].contiguous()
        expected = values.argsort(descending=True, stable=True)
        actual = priority_keys(values).argsort(descending=True)
        self.assertTrue(torch.equal(expected, actual))

    def test_dense_ties_at_context_sized_boundary(self):
        torch.manual_seed(495)
        values = (torch.randint(-7, 8, (3, 65536)).float() * 0.25).to(torch.bfloat16)
        selector = StableIndexTopK(compiled=False)
        expected = (
            values.argsort(dim=-1, descending=True, stable=True)[:, :512]
            .sort(-1)
            .values
        )
        actual = selector(values, 512).sort(-1).values
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(actual, selector(values, 512).sort(-1).values))

    def test_invalid_geometry(self):
        selector = StableIndexTopK(compiled=False)
        for values, k in (
            (torch.zeros(2), 1),
            (torch.zeros(2, dtype=torch.bfloat16), 0),
            (torch.zeros(2, dtype=torch.bfloat16), 3),
            (torch.zeros(4, dtype=torch.bfloat16)[::2], 1),
        ):
            with self.assertRaises(ValueError):
                selector(values, k)


if __name__ == "__main__":
    unittest.main()
