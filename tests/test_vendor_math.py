"""Process-wide Torch settings must be scoped and restored on failures."""

import unittest
import torch
from ds41_vendor import vendor_math, vendor_linear


def flags():
    return (
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )


class VendorMathTests(unittest.TestCase):
    def test_nested_scope_and_exception(self):
        before = flags()
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with vendor_math():
                self.assertEqual(flags(), (False, True, False))
                with vendor_math():
                    self.assertEqual(flags(), (False, True, False))
                self.assertEqual(flags(), (False, True, False))
                raise RuntimeError("injected")
        self.assertEqual(flags(), before)

    def test_call_and_failed_call_restore(self):
        before = flags()
        result = vendor_linear(torch.ones(2, 3), torch.ones(4, 3))
        self.assertTrue(torch.equal(result, torch.full((2, 4), 3.0)))
        self.assertEqual(flags(), before)
        with self.assertRaises(RuntimeError):
            vendor_linear(torch.ones(2, 3), torch.ones(4, 5))
        self.assertEqual(flags(), before)


if __name__ == "__main__":
    unittest.main()
