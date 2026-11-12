import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_expert_churn import check_residency, check_coverage, validate_pi_provider
from qualify_pi import coding_prompt, completion_log


def fixture():
    return {'baseline': {'ready': True, 'missing_groups': 0,
                         'demand_wait_count': 0, 'demand_wait_ns': 0},
            'expert_churn': {'enabled': True, 'seed': 123,
                             'demotions': 0, 'retirement_enqueued_bytes': 0},
            'owner': {'load_failures': 0, 'loaded_bytes': 0, 'reclaimed_bytes': 0,
                      'route_observations': {'native': 0}}}


class ExpertChurnTest(unittest.TestCase):
    def test_baseline_hole_fails_before_wait(self):
        before, after = fixture(), fixture()
        after['baseline']['missing_groups'] = 1
        with self.assertRaises(AssertionError): check_residency(before, after)

    def test_even_one_expert_disk_wait_fails(self):
        for key in ('demand_wait_count', 'demand_wait_ns'):
            before, after = fixture(), fixture()
            after['baseline'][key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, 'disk wait'):
                check_residency(before, after)

    def test_ready_flag_does_not_hide_counter_change(self):
        before, after = fixture(), fixture()
        before['baseline']['demand_wait_count'] = 10
        after['baseline']['demand_wait_count'] = 9
        with self.assertRaises(AssertionError): check_residency(before, after)

    def test_missing_metrics_cannot_pass(self):
        for key in fixture()['baseline']:
            after = fixture()
            del after['baseline'][key]
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_residency(fixture(),after)

    def test_noop_churn_cannot_pass(self):
        with self.assertRaisesRegex(AssertionError, 'demotions'):
            check_coverage(fixture(),fixture(),20,123)

    def test_success_requires_demotion_loading_and_physical_reclaim(self):
        before, after = fixture(), fixture()
        after['expert_churn'].update(demotions=25, retirement_enqueued_bytes=1000)
        after['owner'].update(loaded_bytes=1000, reclaimed_bytes=1000)
        with self.assertRaisesRegex(AssertionError, 'routing'):
            check_coverage(before,after,20,123)
        after['owner']['route_observations']['native']=100
        self.assertEqual(check_coverage(before,after,20,123)['demotions'],25)
        for section,key in [('owner','loaded_bytes'), ('owner','reclaimed_bytes'),
                            ('expert_churn','retirement_enqueued_bytes')]:
            broken=copy.deepcopy(after)
            broken[section][key]=0
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_coverage(before,broken,20,123)
        after['expert_churn']['seed']=124
        with self.assertRaises(AssertionError): check_coverage(before,after,20,123)

    def test_followups_request_actual_new_file_edits(self):
        self.assertIn('test_continuation_4',coding_prompt(4))
        self.assertNotEqual(coding_prompt(4),coding_prompt(5))

    def test_pi_cannot_hit_a_different_server(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'models.json'
            path.write_text(json.dumps({'providers': {'local-ds41': {'baseUrl': 'http://127.0.0.1:8142/v1'}}}))
            validate_pi_provider('http://127.0.0.1:8142',path)
            with self.assertRaises(ValueError):
                validate_pi_provider('http://127.0.0.1:8143',path)

    def test_dedicated_server_log_uses_turn_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'server.log'
            path.write_text('old request\nnew request\n')
            self.assertEqual(completion_log('unused',len('old request\n'),path),'new request\n')


if __name__=='__main__': unittest.main()
