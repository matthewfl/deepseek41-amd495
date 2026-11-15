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
        self.assertEqual(r['non_native'], 100)

    def test_reset_and_impossible_delta_excluded(self):
        r = precision.summarize([sample(1000, 500), sample(10, 2), sample(20, 7), sample(21, 9)])
        self.assertEqual(r['excluded_reset_intervals'], 2)
        self.assertEqual(r['observed_expert_selections'], 10)
        self.assertEqual(r['native_fp4_percent'], 50)

    def test_no_observations_is_not_zero_percent(self):
        r = precision.summarize([sample(10, 2), sample(10, 2)])
        self.assertIsNone(r['native_fp4_percent'])


def usage(sequence, entries):
    return dict(scope='committed_journal_snapshot',
                native_counter='exact_committed_native_fp4',
                sequence=sequence, age_ms=25, entries=entries)


def expert(index, total, native, fmt=1, version=1):
    return dict(layer=0, expert=index, total=total, native=native,
                frequency=0.1, last_window=2,
                observed_format=fmt, observed_version=version)


class PerExpertAccounting(unittest.TestCase):
    def test_exact_counters_across_format_changes(self):
        recorder = precision.UsageRecorder()
        recorder.observe(usage(1, [expert(0, 100, 20, 1), expert(1, 100, 80, 4)]))
        interval = recorder.observe(usage(2, [expert(0, 200, 60, 4, 2), expert(1, 120, 90, 1, 2)]))
        self.assertEqual(interval['total'], 120)
        self.assertEqual(interval['native'], 50)
        self.assertEqual(interval['largest_non_native'][0]['non_native'], 60)
        report = recorder.report()
        self.assertEqual(report['non_native'], 70)
        self.assertEqual(report['experts'][0]['native'], 40)
        self.assertEqual(report['experts'][0]['observed_format'], 4)
        self.assertEqual(report['concentration'][0]['selection_percent'], 100*100/120)

    def test_reset_is_excluded_then_resumes(self):
        recorder = precision.UsageRecorder()
        recorder.observe(usage(10, [expert(0, 100, 50)]))
        recorder.observe(usage(11, [expert(0, 10, 5)]))
        recorder.observe(usage(12, [expert(0, 20, 8)]))
        report = recorder.report()
        self.assertEqual(report['observed_expert_selections'], 10)
        self.assertEqual(report['native_fp4'], 3)
        self.assertEqual(report['excluded_entry_intervals'], 1)

    def test_roster_or_sequence_change_resets_baseline(self):
        recorder = precision.UsageRecorder()
        recorder.observe(usage(10, [expert(0, 100, 50)]))
        recorder.observe(usage(1, [expert(0, 1000, 500)]))
        recorder.observe(usage(2, [expert(0, 1010, 505), expert(1, 10, 5)]))
        self.assertEqual(recorder.report()['excluded_snapshot_intervals'], 2)
        self.assertIsNone(recorder.report()['native_fp4_percent'])

    def test_invalid_or_duplicate_counter_rejected(self):
        with self.assertRaises(ValueError):
            precision.usage_entries(usage(1, [expert(0, 10, 11)]))
        with self.assertRaises(ValueError):
            precision.usage_entries(usage(1, [expert(0, 10, 1), expert(0, 10, 1)]))

    def test_idle_snapshot_has_no_fake_precision(self):
        recorder = precision.UsageRecorder()
        recorder.observe(usage(1, [expert(0, 10, 2, 1)]))
        recorder.observe(usage(1, [expert(0, 10, 2, 4, 2)]))
        self.assertIsNone(recorder.report()['native_fp4_percent'])
        self.assertEqual(recorder.report()['used_experts'], 0)


if __name__ == '__main__':
    unittest.main()
