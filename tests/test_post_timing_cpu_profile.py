from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from perf_cpu_profile import cpu_profile_policy, profile_cached_request

class FakeRecorder:
    def __init__(self, events, start_error=False, clean=True):
        self.events=events;self.status={};self.start_error=start_error;self.clean=clean
    def start(self):
        self.events.append('attach')
        if self.start_error: raise RuntimeError('attachment failed')
    def stop(self):
        self.events.append('flush');self.status['clean_flush']=self.clean;return self.status

class PostTimingCpuProfileTest(unittest.TestCase):
    def test_policy_preserves_uninstrumented_timing(self):
        self.assertFalse(cpu_profile_policy(False, True, None)['timed_requests_instrumented'])
        self.assertTrue(cpu_profile_policy(True, False, None)['timed_requests_instrumented'])
        with self.assertRaises(ValueError):cpu_profile_policy(True, True, None)
        with self.assertRaises(ValueError):cpu_profile_policy(False, True, Path('/sdk'))

    def test_snapshot_and_cached_diagnostic_scope(self):
        events=[];metrics={'backend':{'owner':{'published':23}}};saved=deepcopy(metrics)
        record={'timed_metrics':metrics,'requests':[{'label':'cold64k'},{'label':'continued64k'}]}
        messages=[{'role':'user','content':'cached continuation'}]
        def run(label, given, tokens, target, continued):
            events.append('request');self.assertIs(given,messages)
            self.assertEqual((tokens,target,continued),(128,65536,True))
            result={'label':label};record['requests'].append(result);return result
        profile_cached_request(FakeRecorder(events),record,run,messages,lambda:events.append('save'))
        self.assertEqual(events,['attach','save','request','flush','save'])
        self.assertEqual(record['timed_metrics'],saved)
        self.assertIn('exclude',record['requests'][-1]['scope'])
        self.assertEqual([r['label'] for r in record['requests'] if r['label'] in ('cold64k','continued64k')],['cold64k','continued64k'])
        self.assertEqual(record['perf_cpu']['scope'],'post_timing_cached_diagnostic_only')

    def test_failures_always_flush_and_missing_snapshot_never_attaches(self):
        for start_error in (False,True):
            events=[];record={'timed_metrics':{}}
            def fail(*args):raise RuntimeError('request failed')
            with self.assertRaises(RuntimeError):
                profile_cached_request(FakeRecorder(events,start_error),record,fail,[],lambda:None)
            self.assertEqual(events,['attach','flush'])
        events=[]
        with self.assertRaises(ValueError):profile_cached_request(FakeRecorder(events),{},lambda *a:{},[],lambda:None)
        self.assertEqual(events,[])
        with self.assertRaises(RuntimeError):
            profile_cached_request(FakeRecorder([],clean=False),{'timed_metrics':{}},lambda *a:{},[],lambda:None)

if __name__=='__main__':unittest.main()
