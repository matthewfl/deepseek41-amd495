import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from analyze_cohort_timing import analyze


def timing(tokens=12):
    return (f'[deepseek4-timing] paged-mtp-cohort tokens={tokens} steps=1 '
            'step=180ms full_build=10ms full_set=20ms full_compute=149ms '
            'full_read=1ms engram_wait=15ms')


def cohort(streams=4, rows=12, emitted=8):
    return (f'[ds41-mtp-cohort] streams={streams} verify_rows={rows} '
            f'emitted={emitted} proposed=8 accepted=4 wall_ms=200')


class CohortTimingTests(unittest.TestCase):
    def test_committed_outputs_determine_rate_and_budget(self):
        r = analyze([timing(), cohort()])
        self.assertEqual(r['native_emitted_per_round_wall_second'], 40)
        self.assertEqual(r['required_mean_round_ms_at_target'], 200)
        self.assertEqual(r['verified_rows'], 12)
        self.assertEqual(r['paired_host_mean_ms']['full_set'], 20)
        self.assertEqual(r['wall_minus_target_step_mean_ms'], 20)

    def test_mismatched_shape_is_not_attributed(self):
        r = analyze([timing(8), cohort()])
        self.assertEqual(r['rounds'], 0)
        self.assertEqual(len(r['pairing_errors']), 1)

    def test_partial_batch_cannot_leak_a_stale_interval(self):
        r = analyze([timing(3), cohort(1, 3, 2), cohort()])
        self.assertEqual(r['rounds'], 0)
        self.assertEqual(len(r['pairing_errors']), 1)

    def test_overwritten_and_trailing_intervals_are_explicit(self):
        r = analyze([timing(8), timing(), cohort(), timing()])
        self.assertEqual(r['rounds'], 1)
        self.assertEqual(len(r['pairing_errors']), 1)
        self.assertEqual(r['trailing_unpaired_timing_line'], 4)


if __name__ == '__main__':
    unittest.main()
