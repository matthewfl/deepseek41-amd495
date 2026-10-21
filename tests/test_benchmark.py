import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark


class BenchmarkTests(unittest.TestCase):
    def stream(self, events, done=True):
        rows = ["data: " + json.dumps(event) + "\n\n" for event in events]
        if done:
            rows.append("data: [DONE]\n\n")
        return io.BytesIO("".join(rows).encode())

    def test_heartbeats_and_proposals_are_not_output_token_counts(self):
        usage = {"prompt_tokens": 65536, "completion_tokens": 64,
                 "timings": {"prefilled_tokens": 65536, "cached_prefix_tokens": 0,
                             "prefill_ms": 100000, "decode_ms": 4000}}
        response = self.stream([{"choices": [{"delta": {"role": "assistant"}}]},
                                {"choices": [{"delta": {"content": "some output"}}]},
                                {"usage": usage}])
        measured = benchmark.read_stream(response, benchmark.time.monotonic())
        result = benchmark.summarize(measured, 65536, 64)
        self.assertEqual(result["committed_output_tokens"], 64)
        self.assertEqual(result["decode_tokens_per_s"], 16)
        self.assertAlmostEqual(result["prefill_tokens_per_s"], 655.36)
        self.assertTrue(result["performance_sample_complete"])
        self.assertEqual(measured["generated_text"], "some output")

    def test_one_stream_cannot_change_response_identity(self):
        response = self.stream([{"id": "first", "choices": [{"delta": {"content": "a"}}]},
                                {"id": "other", "usage": {"completion_tokens": 1}}])
        with self.assertRaisesRegex(RuntimeError, "identity"):
            benchmark.read_stream(response, benchmark.time.monotonic())

    def test_cached_decode_is_separate_from_cold_prefill_qualification(self):
        usage = {"prompt_tokens": 65600, "completion_tokens": 128,
                 "timings": {"prefilled_tokens": 8, "cached_prefix_tokens": 65592,
                             "prefill_ms": 20, "decode_ms": 10000}}
        result = benchmark.summarize({"usage": usage}, 65536, 128)
        self.assertTrue(result["decode_sample_complete"])
        self.assertFalse(result["cold_prefill_sample_complete"])
        self.assertFalse(result["performance_sample_complete"])
        self.assertEqual(result["cached_prefix_tokens"], 65592)

    def test_prefix_hits_and_early_stops_cannot_certify_cold_target(self):
        for prompt, output, cached in ((65536, 64, 1024), (65536, 1, 0), (1024, 64, 0)):
            usage = {"prompt_tokens": prompt, "completion_tokens": output,
                     "timings": {"prefilled_tokens": prompt - cached,
                                 "cached_prefix_tokens": cached,
                                 "prefill_ms": 100, "decode_ms": 100}}
            result = benchmark.summarize({"usage": usage}, 65536, 64)
            self.assertFalse(result["performance_sample_complete"])

    def test_stream_errors_and_truncation_are_failures(self):
        for response in (self.stream([{"error": {"message": "failed"}}]),
                         self.stream([{"usage": {}}], done=False),
                         self.stream([])):
            with self.assertRaises(RuntimeError):
                benchmark.read_stream(response, benchmark.time.monotonic())


if __name__ == "__main__":
    unittest.main()
