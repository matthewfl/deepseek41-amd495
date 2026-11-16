import io
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import threading
from unittest.mock import patch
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

    def test_required_speculation_qualifies_actual_http_evidence(self):
        usage = {"prompt_tokens": 65536, "completion_tokens": 64,
                 "timings": {"prefilled_tokens": 65536, "cached_prefix_tokens": 0,
                             "prefill_ms": 100000, "decode_ms": 4000}}
        class Handler(BaseHTTPRequestHandler):
            metadata = {}
            expected_model = "ds41"
            def log_message(self, *_args):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert self.path == '/v1/chat/completions'
                assert body['temperature'] == 0 and body['stream'] is True
                assert body['model'] == self.expected_model
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                final = dict(usage, **self.metadata)
                events = [{'choices': [{'delta': {'content': 'answer'}}]}, {'usage': final}]
                for event in events:
                    self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode())
                self.wfile.write(b'data: [DONE]\n\n')
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cases = [(True, {'spec_decode_ran': True, 'accept_rate': rate})
                     for rate in (0, 0.5, 1)] + [
                (False, {}), (False, {'spec_decode_ran': False, 'accept_rate': 0.8}),
                (False, {'spec_decode_ran': 1, 'accept_rate': 0.8}),
                (False, {'spec_decode_ran': True}),
                *[(False, {'spec_decode_ran': True, 'accept_rate': rate})
                  for rate in (True, '0.5', -0.1, 1.1, float('nan'), float('inf'))]]
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)/'result.json'
                for valid, metadata in cases:
                    with self.subTest(metadata=metadata):
                        Handler.metadata = metadata
                        Handler.expected_model = "ds41-fast-2bit" if valid else "ds41"
                        argv = ['benchmark', '--url', f'http://127.0.0.1:{server.server_port}',
                                '--require-speculation', '--model', Handler.expected_model, '--output', str(output)]
                        with patch.object(sys, 'argv', argv), patch.object(
                                benchmark, 'fit_prompt', return_value=('prompt', 65536)), redirect_stdout(io.StringIO()):
                            code = benchmark.main()
                        result = json.loads(output.read_text())
                        self.assertEqual(code, 0 if valid else 1)
                        self.assertEqual(result['performance_sample_complete'], valid)
                        self.assertEqual(result['model'], Handler.expected_model)
                        self.assertEqual(result['committed_output_tokens'], 64)
                        self.assertEqual(result['speculation_accepted_tokens'], None)
                        if not valid:
                            self.assertIn('required speculation', result['error'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_stream_errors_and_truncation_are_failures(self):
        for response in (self.stream([{"error": {"message": "failed"}}]),
                         self.stream([{"usage": {}}], done=False),
                         self.stream([])):
            with self.assertRaises(RuntimeError):
                benchmark.read_stream(response, benchmark.time.monotonic())


if __name__ == "__main__":
    unittest.main()
