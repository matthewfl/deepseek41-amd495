import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qualification_suite import (DIVERSE_64K, SUITE_LABELS, SUITE_OUTPUT_TOKENS,
                                aggregate_suite, fit_exact_suite_prompt, suite_definition, suite_target_flags)


class QualificationSuiteTests(unittest.TestCase):
    def samples(self):
        return [dict(label=label,actual_prompt_tokens=65536,committed_output_tokens=256,
                     requested_output_tokens=256,prefilled_tokens=65536,cached_prefix_tokens=0,
                     performance_sample_complete=True,uncached_prompt=True,
                     decode_sample_complete=True,cold_prefill_sample_complete=True,
                     decode_s=255/rate,prefill_s=65536/(500+index*10),
                     post_prefill_decode_tokens_per_s=rate,prefill_tokens_per_s=500+index*10)
                for index,(label,rate) in enumerate(zip(SUITE_LABELS,[10,20,30,40]))]

    def test_weighted_aggregate_and_separate_followup(self):
        rows=self.samples()
        result=aggregate_suite(rows+[dict(label='continued64k',decode_s=.001)])
        self.assertEqual(result['post_prefill_output_tokens'],1020)
        self.assertAlmostEqual(result['aggregate_decode_tokens_per_s'],1020/sum(r['decode_s'] for r in rows))
        self.assertAlmostEqual(result['arithmetic_mean_decode_tokens_per_s'],25)
        self.assertLess(result['aggregate_decode_tokens_per_s'],25)
        self.assertAlmostEqual(result['aggregate_prefill_tokens_per_s'],4*65536/sum(r['prefill_s'] for r in rows))

    def test_missing_duplicate_eos_reuse_and_bad_times_fail_closed(self):
        for rows in [self.samples()[:-1],self.samples()+[self.samples()[0]]]:
            with self.assertRaises(ValueError):aggregate_suite(rows)
        for key,value in [('committed_output_tokens',255),('requested_output_tokens',128),
                          ('actual_prompt_tokens',65537),('prefilled_tokens',65535),
                          ('cached_prefix_tokens',1),('uncached_prompt',False),
                          ('decode_sample_complete',False),('cold_prefill_sample_complete',False),
                          ('performance_sample_complete',False),('decode_s',0),
                          ('decode_s',float('nan')),('prefill_s',float('inf'))]:
            with self.subTest(key=key,value=value):
                rows=self.samples();rows[2][key]=value
                with self.assertRaises(ValueError):aggregate_suite(rows)

    def test_decode_is_pooled_but_each_prefill_must_pass(self):
        rows=self.samples()
        for row in rows:row['prefill_s']=65536/600
        rows[0]['prefill_s']=65536/499
        summary=aggregate_suite(rows)
        self.assertGreater(summary['aggregate_prefill_tokens_per_s'],500)
        self.assertAlmostEqual(summary['min_prefill_tokens_per_s'],499)
        self.assertEqual(suite_target_flags(summary,17,500),(True,False))
        rows[0]['prefill_s']=65536/500
        self.assertEqual(suite_target_flags(aggregate_suite(rows),17,500),(True,True))

    def test_fixed_definition_declares_all_four_before_run(self):
        definition=suite_definition()
        self.assertEqual([p['category'] for p in definition['prompts']],['systems','code','science','practical'])
        self.assertEqual(len(set(corpus for _,corpus,_ in DIVERSE_64K)),4)
        self.assertEqual(definition['requested_output_tokens_per_sequence'],SUITE_OUTPUT_TOKENS)
        self.assertEqual(definition['post_prefill_outputs_total'],1020)
        self.assertFalse(definition['cached_followup_in_aggregate'])

    def test_exact_native_count_fitter_preserves_final_task(self):
        calls=[]
        def post(url,body,timeout):
            calls.append(body)
            text=body['messages'][0]['content']
            self.assertTrue(text.endswith('\n\nTASK'))
            return io.StringIO(json.dumps({'input_tokens':130+text.count(' x')}))
        with patch('qualification_suite.fit_prompt',return_value=('base',128)) as fit,patch('qualification_suite.post',side_effect=post):
            text,count=fit_exact_suite_prompt('http://server','corpus','TASK',target=256)
        fit.assert_called_once_with('http://server',128,'corpus',600)
        self.assertEqual(count,256);self.assertEqual(text.count(' x'),126)
        self.assertTrue(all(c['reasoning_effort']=='none' for c in calls))

    def test_fitter_never_accepts_an_oversize_count(self):
        def unreachable(*args):return io.StringIO(json.dumps({'input_tokens':257}))
        with patch('qualification_suite.fit_prompt',return_value=('base',128)),patch('qualification_suite.post',side_effect=unreachable):
            with self.assertRaisesRegex(ValueError,'exact suite context'):
                fit_exact_suite_prompt('http://server','corpus','TASK',target=256)


if __name__=='__main__':unittest.main()
