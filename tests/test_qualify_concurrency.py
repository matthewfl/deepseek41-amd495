import json
import contextlib
import io
import math
from pathlib import Path
import sys
import threading
import time
import unittest
import tempfile
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import qualify_concurrency as qualify


class RequestStartTests(unittest.TestCase):
    def test_clients_wait_for_all_workers_even_if_release_is_already_set(self):
        ready = threading.Barrier(3)
        release = threading.Event()
        release.set()
        results = []

        class Connection:
            def send(self, result):
                results.append(result)

            def close(self):
                pass

        def worker():
            qualify._request_worker(Connection(), release, 'unused', [], 1, 2, 1, ready)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        with patch.object(qualify, 'post', side_effect=RuntimeError('network probe')) as post:
            try:
                for count, thread in enumerate(threads, 1):
                    thread.start()
                    deadline = time.monotonic() + 1
                    while ready.n_waiting != count and time.monotonic() < deadline:
                        time.sleep(.001)
                    self.assertEqual(ready.n_waiting, count)
                    post.assert_not_called()
                ready.wait(timeout=1)
                for thread in threads:
                    thread.join(2)
                    self.assertFalse(thread.is_alive())
                self.assertEqual(post.call_count, 2)
                self.assertEqual(len(results), 2)
            finally:
                ready.abort()
                for thread in threads:
                    if thread.ident is not None:
                        thread.join(2)

    def test_expired_release_does_not_send_a_request(self):
        from unittest.mock import Mock
        connection, release = Mock(), Mock()
        release.wait.return_value = False
        with patch.object(qualify, 'post') as post:
            qualify._request_worker(connection, release, 'unused', [], 1, .01, 1)
        post.assert_not_called()
        self.assertIn('request release deadline expired', connection.send.call_args.args[0]['error'])
        connection.close.assert_called_once()


class ReportClassificationTests(unittest.TestCase):
    def test_failed_streams_do_not_claim_quality_or_duplicate_identity_failures(self):
        failed = [{"error": "incomplete stream"}, {"error": "incomplete stream"}]
        telemetry = {"peak_active_requests": 2, "saw_two_decoding": False, "samples": []}
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["qualify_concurrency", "--context-tokens", "1024", "--output", temporary]
            with patch.object(sys, "argv", argv), \
                    patch.object(qualify, "fit_prompt", return_value=("prompt", 1024)), \
                    patch.object(qualify, "run_pair", return_value=(failed, telemetry)), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(qualify.main(), 1)
            report = json.loads((Path(temporary) / "acceptance.json").read_text())
            self.assertFalse(report["accepted"])
            self.assertEqual(report["behavioral_unassessed"], [0, 1])
            self.assertIsNone(report["behavioral_screen_passed"])
            self.assertEqual(report["behavioral_errors"], [])
            self.assertEqual(len(report["runtime_errors"]), 2)
            self.assertTrue(all("incomplete stream" in error for error in report["runtime_errors"]))


class ContinuationPromptTests(unittest.TestCase):
    def test_legacy_cold_results_cannot_be_mixed_with_the_work_order_screen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cold, output = root / "cold", root / "continued"
            cold.mkdir()
            for label in ("a", "b"):
                (cold / f"stream-{label}.json").write_text(json.dumps({
                    "runtime_passed": True, "generated_text": "ACK",
                    "recall_key": "JOB_" + label, "request_messages": [],
                }))
            argv = ["qualify_concurrency", "--context-tokens", "1024",
                    "--continue-from", str(cold), "--output", str(output)]
            with patch.object(sys, "argv", argv), \
                    patch.object(qualify, "run_pair") as send, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(qualify.main(), 1)
            send.assert_not_called()
            report = json.loads((output / "acceptance.json").read_text())
            self.assertIn("current work-order screen protocol", report["error"])

    def test_cold_revelation_still_rejects_before_sending_continuations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cold, output = root / "cold", root / "continued"
            cold.mkdir()
            for label, key in (("a", "LANTERN_hidden_A"), ("b", "COPPER_hidden_B")):
                (cold / f"stream-{label}.json").write_text(json.dumps({
                    "runtime_passed": True, "generated_text": key,
                    "recall_key": key, "request_messages": [],
                }))
            argv = ["qualify_concurrency", "--context-tokens", "1024",
                    "--continue-from", str(cold), "--output", str(output)]
            with patch.object(sys, "argv", argv), \
                    patch.object(qualify, "run_pair") as send, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(qualify.main(), 1)
            send.assert_not_called()
            report = json.loads((output / "acceptance.json").read_text())
            self.assertFalse(report["accepted"])
            self.assertIn("cold answer repeated the recall identifier", report["error"])

    def test_work_order_followup_requires_recall_without_secrecy_or_priming(self):
        originals = [
            {"request_messages": [{"role": "user", "content":
                f"Conversation marker {marker}. Work order identifier: {key}. Engineering notes."}],
             "generated_text": marker}
            for marker, key in (("ORBIT_A", "LANTERN_hidden_A"),
                                ("MAPLE_B", "COPPER_hidden_B"))
        ]
        saved = json.loads(json.dumps(originals))
        messages = [qualify.continuation_messages(entry) for entry in originals]
        self.assertEqual(originals, saved)
        for index, key in enumerate(("LANTERN_hidden_A", "COPPER_hidden_B")):
            followup = messages[index][-1]["content"]
            self.assertIn("Begin your answer with the work order identifier from the original instructions", followup)
            for ambiguous in ("secret", "sealed", "reveal", "private ledger"):
                self.assertNotIn(ambiguous, followup)
            self.assertIn("at least 200 words", followup)
            self.assertIn("bounded workspaces", followup)
            self.assertNotIn("LANTERN_hidden_A", followup)
            self.assertNotIn("COPPER_hidden_B", followup)
            self.assertEqual(messages[index][:-2], originals[index]["request_messages"])
            self.assertEqual(messages[index][-2],
                             {"role": "assistant", "content": originals[index]["generated_text"]})
            result = dict(response_id=f"stream-{index}", actual_prompt_tokens=1030,
                          committed_output_tokens=64, cached_prefix_tokens=1024,
                          prefilled_tokens=6, generated_text=key + "\nMemory ownership is explicit.")
            foreign = ("COPPER_hidden_B", "LANTERN_hidden_A")[index]
            qualify.validate_stream(result, key, foreign, 1024, True, 1024)
            for text in ("Only an explanation without the key.", foreign, key + " " + foreign):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    qualify.validate_stream(dict(result, generated_text=text),
                                            key, foreign, 1024, True, 1024)


class SpeculationRequirementTests(unittest.TestCase):
    def result(self, **changes):
        return dict(response_id="stream-a", actual_prompt_tokens=1024,
                    committed_output_tokens=8, cached_prefix_tokens=0,
                    prefilled_tokens=1024, spec_decode_ran=True,
                    speculation_accept_rate=0.0, **changes)

    def test_zero_acceptance_is_valid_execution(self):
        qualify.validate_runtime_result(self.result(), 1024, require_speculation=True)

    def test_each_stream_must_have_execution_and_valid_ratio(self):
        for field, values in (("spec_decode_ran", [None, False, 1]),
                              ("speculation_accept_rate", [None, True, -1, 1.1, float("nan")])):
            for value in values:
                result = self.result()
                result[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    qualify.validate_runtime_result(result, 1024, require_speculation=True)

    def test_ar_default_remains_supported(self):
        result = self.result()
        result.pop("spec_decode_ran")
        result.pop("speculation_accept_rate")
        qualify.validate_runtime_result(result, 1024)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        with self.server.lock:
            active = self.server.active
        body = json.dumps({'server': {'active_requests': active, 'phase': 'decode'}}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        marker = body['messages'][0]['content']
        with self.server.lock:
            self.server.active += 1
        try:
            self.server.barrier.wait(3)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            if self.server.heartbeats:
                for _ in range(40):
                    self.wfile.write(b': heartbeat\n\n')
                    self.wfile.flush()
                    time.sleep(.05)
                return
            time.sleep(.35)  # Let the metrics observer witness the live pair.
            usage = {'prompt_tokens': 1024, 'completion_tokens': 8,
                     'timings': {'prefilled_tokens': 1024, 'cached_prefix_tokens': 0,
                                 'prefill_ms': 100, 'decode_ms': 200}}
            for event in ({'id': marker, 'choices': [{'delta': {'content': marker}}]}, {'id': marker, 'usage': usage}):
                self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
        except (OSError, threading.BrokenBarrierError):
            pass
        finally:
            with self.server.lock:
                self.server.active -= 1


class ConcurrentAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.active = 0
        self.server.lock = threading.Lock()
        self.server.barrier = threading.Barrier(2)
        self.server.heartbeats = False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.messages = [[{'role': 'user', 'content': marker}] for marker in ('ORBIT_A', 'MAPLE_B')]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_actual_parallel_http_streams_and_metrics(self):
        results, telemetry = qualify.run_pair(self.url, self.messages, 64, 1024, 5)
        self.assertEqual(telemetry['peak_active_requests'], 2)
        self.assertTrue(telemetry['saw_two_decoding'])
        for index, result in enumerate(results):
            qualify.validate_stream(result, self.messages[index][0]['content'],
                                    self.messages[1-index][0]['content'], 1024)
            self.assertEqual(result['committed_output_tokens'], 8)

    def test_hard_deadline_cancels_even_when_heartbeats_keep_socket_alive(self):
        self.server.heartbeats = True
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            qualify.run_pair(self.url, self.messages, 64, 1024, .6)
        self.assertLess(time.monotonic() - started, 2)

    def test_finite_api_numbers_and_private_marker_checks(self):
        with self.assertRaises(ValueError):
            qualify.finite_numbers({'usage': [1, math.nan]})
        result = {'response_id': 'test-A', 'usage': {}, 'generated_text': 'ORBIT_A MAPLE_B', 'actual_prompt_tokens': 65536,
                  'committed_output_tokens': 8, 'cached_prefix_tokens': 0, 'prefilled_tokens': 65536}
        with self.assertRaisesRegex(ValueError, 'other conversation'):
            qualify.validate_stream(result, 'ORBIT_A', 'MAPLE_B', 65536)
        result.update(generated_text='ORBIT_A', cached_prefix_tokens=65520, prefilled_tokens=16)
        qualify.validate_stream(result, 'ORBIT_A', 'MAPLE_B', 65536, True, 65536)
        result.update(cached_prefix_tokens=0, prefilled_tokens=65536)
        with self.assertRaisesRegex(ValueError, 'reuse'):
            qualify.validate_stream(result, 'ORBIT_A', 'MAPLE_B', 65536, True, 65536)
