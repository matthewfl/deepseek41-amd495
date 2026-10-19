"""CPU analytical checks for shift-invariant output-distribution diagnostics."""

import unittest
import torch
from ds41_quality import distribution_metrics


class QualityTests(unittest.TestCase):
    def test_constant_shift(self):
        ref = torch.tensor([[1.0, 2.0, 3.0], [4.0, -1.0, 1.0]])
        result = distribution_metrics(ref, ref + 100)
        self.assertGreater(result["nmse"], 100)
        self.assertLess(result["centered_logit_nmse"], 1e-25)
        self.assertEqual(result["mean_kl_reference_to_candidate"], 0)
        self.assertEqual(result["mean_total_variation"], 0)
        self.assertEqual(result["top1_agreement"], 1)

    def test_changed_winner(self):
        result = distribution_metrics(
            torch.tensor([[0.0, 10.0]]), torch.tensor([[10.0, 0.0]]), top_k=1
        )
        self.assertEqual(result["top1_agreement"], 0)
        self.assertEqual(result["top_k_overlap"], 0)
        self.assertGreater(result["mean_total_variation"], 0.999)
        self.assertGreater(result["mean_kl_reference_to_candidate"], 9.99)

    def test_finite_and_shape_validation(self):
        with self.assertRaises(ValueError):
            distribution_metrics(torch.ones(2), torch.ones(3))
        with self.assertRaises(ValueError):
            distribution_metrics(torch.ones(2), torch.tensor([0.0, float("nan")]))
        result = distribution_metrics(
            torch.tensor([-10000.0, 10000.0]), torch.tensor([-10000.0, 10000.0])
        )
        self.assertEqual(result["mean_kl_reference_to_candidate"], 0)


if __name__ == "__main__":
    unittest.main()
