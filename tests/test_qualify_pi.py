"""Fast checks for the live-pi acceptance harness (no model needed here)."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('qualify_pi', Path(__file__).resolve().parents[1] / 'tools/qualify_pi.py')
pi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pi)


class PiAcceptanceTest(unittest.TestCase):
    def test_independent_checks_reject_claimed_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'calc.py').write_text('def add(a,b): return a-b\n')
            (root / 'test_calc.py').write_text('import unittest\n')
            with self.assertRaises(subprocess.CalledProcessError):
                pi.verify(root, 1)

    def test_continuation_checks_require_preserved_functions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'calc.py').write_text('def add(a,b): return a+b\n')
            (root / 'test_calc.py').write_text('import unittest\n')
            with self.assertRaises(subprocess.CalledProcessError):
                pi.verify(root, 2)

    def test_events_require_actual_tools_and_no_api_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events'
            path.write_text(json.dumps({'type':'message_end','message':{'role':'assistant'}}))
            with self.assertRaises(AssertionError):
                pi.validate_events(path)
            path.write_text('\n'.join(json.dumps(e) for e in [
                {'type':'tool_execution_start'},
                {'type':'message_end', 'message':{'role':'assistant','stopReason':'error'}}]))
            with self.assertRaises(AssertionError):
                pi.validate_events(path)

    def test_tps_guard_rejects_slow_or_missing_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory) / 'server.log'
            for text in ('', '[server] chat DONE abc ok=true in=100 out=20 finish=stop slot=0 prefill=0.5s decode=2.0s'):
                with self.subTest(text=text), patch.object(pi.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=text)):
                    with self.assertRaises(AssertionError):
                        pi.performance_since('unit', 'cursor', 17, evidence)

    def test_tps_uses_decode_not_prefill_or_tool_time(self):
        with tempfile.TemporaryDirectory() as directory:
            text = '[server] chat DONE abc ok=true in=100 out=40 finish=stop slot=0 prefill=10.0s decode=2.0s'
            with patch.object(pi.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=text)):
                result = pi.performance_since('unit', 'cursor', 17, Path(directory) / 'log')
            self.assertEqual(result['decode_tps'], 20)

    def test_unrelated_or_missing_request_logs_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            text = '[server] chat DONE abc ok=true in=100 out=40 finish=stop slot=0 prefill=1.0s decode=2.0s'
            with patch.object(pi.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=text)):
                with self.assertRaisesRegex(AssertionError, 'pi model responses'):
                    pi.performance_since('unit', 'cursor', 17, Path(directory) / 'log', 2)

    def test_coding_continuation_cannot_pass_without_cache_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            text='[server] chat DONE abc ok=true in=100 out=40 finish=stop slot=0 prefill=1.0s decode=2.0s'
            with patch.object(pi.subprocess,'run',return_value=subprocess.CompletedProcess([],0,stdout=text)):
                with self.assertRaisesRegex(AssertionError,'did not exercise cached bulk'):
                    pi.performance_since('unit','cursor',17,Path(directory)/'log',require_bulk=True)

    def test_cached_long_suffix_requires_bulk_and_latency_gate(self):
        hit='[pc] lookup hit slot=1 prefix_len=14966 (of 15460 total)\n'
        done='[server] chat DONE abc ok=true in=15460 out=92 finish=stop slot=0 prefill=36.283s decode=4.004s'
        with self.assertRaisesRegex(AssertionError,'did not use bulk'):
            pi.bulk_continuations(hit+done)
        bulk='[ds41-bulk-prefill] restored_tokens=14966 new_tokens=493 rows=512\n'
        with self.assertRaisesRegex(AssertionError,'prefill.*below'):
            pi.bulk_continuations(hit+bulk+done)
        result=pi.bulk_continuations(hit+bulk+done.replace('36.283s','2.0s'))
        self.assertEqual(result[0]['new_tokens'],494)
        self.assertEqual(result[0]['prefill_tps'],247)
        with self.assertRaisesRegex(AssertionError,'did not use bulk'):
            pi.bulk_continuations(hit+bulk.replace('14966','0')+done)

    def test_independent_checks_accept_complete_solution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'calc.py').write_text(
                'def add(a,b): return a+b\n'
                'def clamp(v,lo,hi):\n'
                '    if lo>hi: raise ValueError()\n'
                '    return min(hi,max(lo,v))\n'
                'def sum_nonnegative(v): return sum(x for x in v if x>=0)\n')
            (root / 'test_calc.py').write_text(
                'import unittest, calc\n'
                'class TestCalc(unittest.TestCase):\n'
                '    def test_add(self): self.assertEqual(calc.add(1,2),3)\n')
            self.assertIn('Ran 1 test', pi.verify(root, 3))

    def test_client_timeout_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(subprocess.TimeoutExpired):
                pi.run_bounded([sys.executable, '-c', 'import time; time.sleep(60)'],
                               root, .05, root/'out', root/'err')


if __name__ == '__main__':
    unittest.main()
