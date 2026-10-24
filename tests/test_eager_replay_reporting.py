from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qualify_speculation import eager_replay_summaries


class ReplayEvidenceTest(unittest.TestCase):
    def test_only_complete_terminal_evidence(self):
        complete = ('[cuda-eager-replay-summary] captures=2 replays=7 warmups=3 '
                    'evictions=1 key_misses=3 fallbacks=4 scope_eligible=16 '
                    'graph_nodes=4096 last_fallback=missing_lease last_eviction=arena_retired')
        rows = eager_replay_summaries('\n'.join([
            'GGML_CUDA_EAGER_REPLAY=1',
            '[cuda-eager-replay-summary] replays=999',
            'user text ' + complete,
            complete,
            complete.replace('replays=7', 'replays=bad'),
        ]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['replays'], 7)
        self.assertEqual(rows[0]['last_fallback'], 'missing_lease')
        self.assertEqual(eager_replay_summaries(''), [])

    def test_multiple_contexts_preserve_separate_counts(self):
        prefix = ('[cuda-eager-replay-summary] captures=1 replays={} warmups=1 '
                  'evictions=0 key_misses=1 fallbacks=0 scope_eligible=3 graph_nodes=2')
        rows = eager_replay_summaries(prefix.format(0) + '\n' + prefix.format(5))
        self.assertEqual([row['replays'] for row in rows], [0, 5])

    def test_optional_resource_counters_preserve_old_required_contract(self):
        line = ('[cuda-eager-replay-summary] captures=1 replays=2 warmups=1 '
                'evictions=3 key_misses=4 fallbacks=0 scope_eligible=4 graph_nodes=5 '
                'hip_nodes_current=9 signature_capacity_peak=100 evicted_execs_range=2 '
                'live_execs_current=bad')
        row=eager_replay_summaries(line)[0]
        self.assertEqual(row['hip_nodes_current'],9)
        self.assertEqual(row['signature_capacity_peak'],100)
        self.assertEqual(row['evicted_execs_range'],2)
        self.assertNotIn('live_execs_current',row)
        self.assertEqual(eager_replay_summaries(line.replace('captures=1 ',' captures=bad ')),[])
