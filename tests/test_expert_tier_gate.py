import unittest
from tools.qualify_expert_tiers import fraction, observation


class ExpertTierGateTests(unittest.TestCase):
    def test_fresh_usage_wins_over_stale_owner_metrics(self):
        metrics = {'backend': {'owner_snapshot_valid': True,
            'owner': {'route_observations': {'total': 10, 'native': 0}},
            'baseline': {'missing_groups': 0, 'demand_wait_count': 0,
                         'replacement_reclaimed_bytes': 2048, 'covered_groups': 1}}}
        usage = {'scope': 'committed_journal_snapshot',
                 'native_counter': 'exact_committed_native_fp4',
                 'entries': [{'total': 70, 'native': 50}, {'total': 30, 'native': 10}]}
        result = observation(metrics, usage)
        self.assertEqual(result['total'], 100)
        self.assertEqual(result['native'], 60)
        self.assertEqual(fraction({'total': 0, 'native': 0}, result)['native_percent'], 60)

    def test_reject_counter_reset_and_invalid_precision_delta(self):
        with self.assertRaises(RuntimeError):
            fraction({'total': 100, 'native': 50}, {'total': 90, 'native': 45})
        with self.assertRaises(RuntimeError):
            fraction({'total': 100, 'native': 50}, {'total': 110, 'native': 70})


if __name__ == '__main__':
    unittest.main()
