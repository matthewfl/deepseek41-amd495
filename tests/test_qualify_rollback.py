import copy
import importlib.util
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location('qualify_rollback', TOOLS/'qualify_rollback.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RollbackQualificationTests(unittest.TestCase):
    def run_case(self, states=('queued', 'persisting', 'published'), target='a'*64,
                 after_id=None, after_version=8, swapped=False, unavailable=False,
                 ready=True, mismatched=False, post_error=False, seconds=5):
        before = {'layer': 2, 'expert': 7, 'version': 7, 'current_id': 'b'*64,
                  'previous_id': target, 'rollback_available': not unavailable}
        metrics = {'readiness': {'ready': ready}, 'backend': {
            'maintenance': {'poisoned': False, 'sampler_failed': False, 'stopping': False},
            'memory': {'sample_valid': True, 'sample_age_ms': 0,
                       'process_swap_bytes': int(swapped)}}}
        clock = [0.0]
        calls = []
        sequence = iter(states)
        def operation(state):
            return {'operation': 3, 'layer': 2, 'expert': 7, 'expected_version': 7,
                    'target_id': 'c'*64 if mismatched else target, 'state': state, 'error': ''}
        def request(url, method, body, timeout):
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 30)
            calls.append((url, method, body))
            path = url.removeprefix('http://127.0.0.1:8142')
            if path == '/health': return {'status': 'ok'}
            if path == '/ready': return {'ready': ready}
            if path == '/metrics': return copy.deepcopy(metrics)
            if path == '/admin/experts/2/7':
                if not any(method == 'POST' for _, method, _ in calls): return dict(before)
                return {**before, 'current_id': target if after_id is None else after_id,
                        'version': after_version}
            if path == '/admin/experts/rollback' and method == 'POST':
                self.assertEqual(body, {'layer': 2, 'expert': 7, 'expected_version': 7})
                if post_error: raise OSError('ambiguous transport failure')
                return operation(next(sequence))
            if path == '/admin/experts/rollback/3':
                return operation(next(sequence, 'persisting'))
            raise AssertionError(path)
        result = MODULE.qualify('http://127.0.0.1:8142', 2, 7, seconds, .1,
                                request=request, clock=lambda: clock[0],
                                sleep=lambda seconds: clock.__setitem__(0, clock[0]+seconds))
        return result, calls

    def test_published_durable_target_and_version_required(self):
        for target in ('a'*64, ''):
            with self.subTest(target=target):
                result, calls = self.run_case(target=target)
                self.assertEqual(result['qualification_status'], 'complete')
                self.assertEqual(result['recorded_target_id'], target)
                self.assertEqual([v['status']['state'] for v in result['operations']],
                                 ['queued', 'persisting', 'published'])
                self.assertEqual(sum(method=='POST' for _, method, _ in calls), 1)
                self.assertIn('before', result)
                self.assertIn('after', result)
                self.assertGreaterEqual(len(result['observations']), 2)

    def test_persisting_is_not_durable_success_and_timeout_is_bounded(self):
        result, calls = self.run_case(states=('persisting',), seconds=.25)
        self.assertEqual(result['qualification_status'], 'inconclusive')
        self.assertEqual(result['stopped_reason'], 'deadline_reached')
        self.assertLessEqual(result['elapsed_s'], .25)
        self.assertEqual(sum(method=='POST' for _, method, _ in calls), 1)

    def test_stale_failed_cancelled_and_wrong_resident_do_not_pass(self):
        for state in ('stale', 'failed', 'cancelled'):
            with self.subTest(state=state):
                result, _ = self.run_case(states=(state,))
                self.assertEqual(result['qualification_status'], 'inconclusive')
        for options in ({'after_id': 'c'*64}, {'after_version': 7}, {'mismatched': True}):
            with self.subTest(options=options):
                result, _ = self.run_case(states=('published',), **options)
                self.assertEqual(result['qualification_status'], 'inconclusive')

    def test_unhealthy_swapped_or_unavailable_never_mutates(self):
        for options in ({'swapped': True}, {'ready': False}, {'unavailable': True}):
            with self.subTest(options=options):
                result, calls = self.run_case(**options)
                self.assertEqual(result['qualification_status'], 'inconclusive')
                self.assertFalse(any(method=='POST' for _, method, _ in calls))

    def test_ambiguous_post_is_never_retried(self):
        result, calls = self.run_case(post_error=True)
        self.assertTrue(result['mutation_attempted'])
        self.assertEqual(sum(method=='POST' for _, method, _ in calls), 1)
        self.assertEqual(result['qualification_status'], 'inconclusive')

    def test_rejects_nonlocal_origin_and_unbounded_controls(self):
        for url in ('http://example.com:8142', 'http://127.0.0.1:8142/path',
                    'http://user@127.0.0.1:8142'):
            with self.assertRaises(ValueError): MODULE.qualify(url, 2, 7)
        for seconds in (0, 601):
            with self.assertRaises(ValueError):
                MODULE.qualify('http://127.0.0.1:8142', 2, 7, seconds)
        for layer, expert in ((-1, 7), (40, 7), (2, 384)):
            with self.assertRaises(ValueError): MODULE.qualify('http://127.0.0.1:8142', layer, expert)


if __name__ == '__main__':
    unittest.main()
