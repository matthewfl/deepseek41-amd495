import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import qualify_fair_serving as q


class FairServingEvidenceTests(unittest.TestCase):
    def test_heartbeats_do_not_count_as_decode_progress(self):
        gate = threading.Event()
        stream = [b': heartbeat\n', b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
                  b'data: {"choices":[{"delta":{"content":"a"}}]}\n',
                  b'data: {"usage":{"completion_tokens":1}}\n', b'data: [DONE]\n']
        with patch.object(q.time, 'monotonic', side_effect=[12., 13.]):
            result = q.consume(stream, 10., gate)
        self.assertEqual(result['payload_times'], [12.])
        self.assertTrue(gate.is_set())

    def test_incomplete_stream_and_server_error_fail(self):
        for stream in ([b': heartbeat\n'], [b'data: {"error":{"message":"failed"}}\n']):
            with self.assertRaises(RuntimeError):
                q.consume(stream, 0., threading.Event())

    def test_aggregate_completion_does_not_hide_starvation(self):
        def result(start, times):
            return {'started': start, 'payload_times': times,
                    'usage': {'completion_tokens': len(times)}}
        # Both finish, but anchor is silent throughout the newcomer's prefill.
        results = [result(0, [1, 12]), result(2, [11, 12])]
        errors = q.assess(results, 5)
        self.assertTrue(any('payload gap' in error for error in errors))
        self.assertTrue(any('anchor made no' in error for error in errors))
        self.assertEqual(q.assess([result(0, [1, 3, 5, 7]), result(2, [6, 7])], 5), [])

    def test_each_client_is_checked_not_just_anchor(self):
        results = [{'started': 0, 'payload_times': [1, 3], 'usage': {'completion_tokens': 2}},
                   {'started': 2, 'payload_times': [4, 20], 'usage': {'completion_tokens': 2}},
                   {'error': 'deadline exceeded'}]
        errors = q.assess(results, 5)
        self.assertTrue(any('client 1: payload gap' in error for error in errors))
        self.assertTrue(any('client 2: deadline' in error for error in errors))


if __name__ == '__main__':
    unittest.main()
