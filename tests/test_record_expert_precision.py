import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('precision', Path(__file__).parents[1] / 'tools/record_expert_precision.py')
precision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(precision)


def sample(total, native):
    return {'routes': {'total': total, 'native': native}}


class PrecisionAccounting(unittest.TestCase):
    def test_interval_not_lifetime_fraction(self):
        r = precision.summarize([sample(1000, 10), sample(1100, 60), sample(1200, 110)])
        self.assertEqual(r['observed_expert_selections'], 200)
        self.assertEqual(r['native_fp4_percent'], 50)
        self.assertEqual(r['compact_iq2_q2'], 100)

    def test_reset_and_impossible_delta_excluded(self):
        r = precision.summarize([sample(1000, 500), sample(10, 2), sample(20, 7), sample(21, 9)])
        self.assertEqual(r['excluded_reset_intervals'], 2)
        self.assertEqual(r['observed_expert_selections'], 10)
        self.assertEqual(r['native_fp4_percent'], 50)

    def test_no_observations_is_not_zero_percent(self):
        r = precision.summarize([sample(10, 2), sample(10, 2)])
        self.assertIsNone(r['native_fp4_percent'])


if __name__ == '__main__':
    unittest.main()
