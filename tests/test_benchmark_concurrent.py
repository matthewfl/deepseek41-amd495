import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from benchmark_concurrent import summarize_cohort, summarize_prefill


class CohortTimingTests(unittest.TestCase):
    def sample(self, first, finish, native):
        return dict(request_started_monotonic=100.0, request_finished_monotonic=finish,
                    time_to_first_token_s=first, committed_output_tokens=101,
                    decode_s=native, decode_sample_complete=True)

    def test_overlapping_streams_use_shared_window(self):
        samples = [self.sample(2, 112, 10), self.sample(4, 114, 10),
                   self.sample(3, 113, 10), self.sample(2, 112, 10)]
        result = summarize_cohort(samples, 101)
        self.assertAlmostEqual(result['aggregate_post_prefill_decode_tokens_per_s'], 400/12)
        self.assertEqual(result['per_stream_post_prefill_decode_tokens_per_s'], [10]*4)
        self.assertEqual(result['client_batch_wall_s'], 14)
        self.assertEqual(result['post_prefill_output_tokens'], 400)
        self.assertTrue(result['all_streams_decode_overlap'])
        self.assertEqual(result['all_stream_decode_overlap_s'], 8)

    def test_disjoint_decode_intervals_do_not_prove_concurrent_decode(self):
        samples = [self.sample(2, 104, 2), self.sample(5, 107, 2)]
        result = summarize_cohort(samples, 101)
        self.assertFalse(result['all_streams_decode_overlap'])
        self.assertEqual(result['all_stream_decode_overlap_s'], 0)

    def test_short_output_cannot_qualify_full_sample(self):
        sample = self.sample(2, 112, 10)
        sample['committed_output_tokens'] = 64
        with self.assertRaisesRegex(ValueError, 'complete requested output'):
            summarize_cohort([sample], 101)

    def test_missing_output_is_not_a_valid_rate(self):
        sample = self.sample(2, 112, 10)
        sample['decode_sample_complete'] = False
        with self.assertRaises(ValueError):
            summarize_cohort([sample], 101)
        sample['decode_sample_complete'] = True
        sample['decode_s'] = 0
        with self.assertRaises(ValueError):
            summarize_cohort([sample], 101)


class PrefillTimingTests(unittest.TestCase):
    def sample(self, start, first, cached=0):
        return dict(request_started_monotonic=start, time_to_first_token_s=first,
                    actual_prompt_tokens=1000, cached_prefix_tokens=cached,
                    prefilled_tokens=1000-cached, committed_output_tokens=1)

    def test_one_shared_wall_includes_queueing_and_needs_no_decode(self):
        samples = [self.sample(100+i/2, 10-i/2) for i in range(4)]
        r = summarize_prefill(samples, 1000, True)
        self.assertEqual(r['prefill_shared_wall_s'], 10)
        self.assertEqual(r['aggregate_fresh_prefill_tokens_per_s'], 400)
        self.assertEqual(r['prefill_fresh_tokens'], 4000)
        self.assertTrue(r['all_prompts_fresh'])

    def test_cached_tokens_cannot_qualify_fresh_prefill(self):
        sample = self.sample(100, 10, 900)
        with self.assertRaisesRegex(ValueError, 'restored cached'):
            summarize_prefill([sample], 1000, True)
        r = summarize_prefill([sample])
        self.assertEqual(r['aggregate_fresh_prefill_tokens_per_s'], 10)
        self.assertFalse(r['all_prompts_fresh'])

    def test_incomplete_or_incorrect_accounting_is_rejected(self):
        sample = self.sample(100, 10)
        sample['prefilled_tokens'] = 999
        with self.assertRaises(ValueError):
            summarize_prefill([sample], 1000, True)
        sample = self.sample(100, 10)
        sample['committed_output_tokens'] = 0
        with self.assertRaises(ValueError):
            summarize_prefill([sample], 1000, True)


if __name__ == '__main__':
    unittest.main()
