import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from qualify_prefill_precision import assess


class PrefillPrecisionTests(unittest.TestCase):
    def sample(self, **kwargs):
        return dict(performance_sample_complete=True, spec_decode_ran=False,
                    committed_output_tokens=2, prefill_tokens_per_s=501,
                    cached_prefix_tokens=0, **kwargs)

    def test_decode_cannot_push_half_precision_over_target(self):
        result=assess(self.sample(),100000,50100)
        self.assertFalse(result['precision_pass'])
        self.assertFalse(result['passed'])

    def test_both_gates_required_on_same_interval(self):
        self.assertTrue(assess(self.sample(),100000,60000)['passed'])
        slow=self.sample();slow['prefill_tokens_per_s']=500
        self.assertFalse(assess(slow,100000,60000)['passed'])
        self.assertFalse(assess(self.sample(),100000,50000)['passed'])

    def test_incomplete_cached_or_speculative_not_qualified(self):
        for field,value in [('performance_sample_complete',False),('cached_prefix_tokens',100),
                            ('spec_decode_ran',True),('committed_output_tokens',1)]:
            sample=self.sample();sample[field]=value
            with self.assertRaises(ValueError):assess(sample,100000,60000)

    def test_counter_domain(self):
        for total,native in [(0,0),(100,101),(100,-1)]:
            with self.assertRaises(ValueError):assess(self.sample(),total,native)
