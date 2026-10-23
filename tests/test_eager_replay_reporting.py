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
