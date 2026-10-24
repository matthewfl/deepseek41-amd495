import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_speculation import request_replay_snapshots
FIELDS='captures replays warmups evictions key_misses fallbacks scope_eligible evicted_signatures_lru evicted_execs_lru evicted_signatures_range evicted_execs_range evicted_signatures_arena evicted_execs_arena evicted_signatures_provider evicted_execs_provider evicted_signatures_other evicted_execs_other'.split()
def pair(request,n):
 return f'[ds4-spec-summary] request={request} start_pos=65536 steps=3\n[ds4-spec-replay] request={request} available=1 '+ ' '.join(f'{k}={n}' for k in FIELDS)+' hip_nodes_current=4 live_execs_current=2 signature_capacity_current=100\n'
class SnapshotTests(unittest.TestCase):
 def test_exact_requests_and_deltas(self):
  d=request_replay_snapshots(pair(17,2)+pair(19,5));self.assertTrue(d['valid'])
  a,b=d['snapshots'];self.assertIsNone(a['delta_from_previous_snapshot'])
  self.assertEqual(b['request'],19);self.assertEqual(b['previous_request'],17)
  self.assertEqual(b['delta_from_previous_snapshot']['replays'],3)
  self.assertEqual(b['native_summary']['request'],'19')
 def test_restart_duplicate_and_missing_summary(self):
  for log in [pair(17,5)+pair(19,2),pair(17,2)+pair(17,3),pair(17,2).split('\n',1)[1]]:
   self.assertFalse(request_replay_snapshots(log)['valid'])
 def test_unavailable_breaks_delta_chain(self):
  d=request_replay_snapshots(pair(1,2)+'[ds4-spec-summary] request=2\n[ds4-spec-replay] request=2 available=0\n'+pair(3,4))
  self.assertTrue(d['valid']);self.assertIsNone(d['snapshots'][-1]['delta_from_previous_snapshot'])
if __name__=='__main__':unittest.main()
