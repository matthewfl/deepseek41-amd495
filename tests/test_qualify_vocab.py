import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from qualify_vocab import counters,counter_delta,validate_response

class VocabQualificationTest(unittest.TestCase):
    def test_counter_replays_and_mixed_lanes_remain_separate(self):
        before=counters("[ds41-vocab] binary_lanes=2\n[ds41-vocab] exact_lanes=1\n")
        after=counters("noise\n[ds41-vocab] binary_lanes=2\n[ds41-vocab] exact_lanes=1\n"
                       "[ds41-vocab] exact_lanes=5\n[ds41-vocab] binary_lanes=7\n")
        self.assertEqual(counter_delta(before,after),{"binary":5,"exact":4})

    def test_prompt_accounting_rejects_inconsistent_cache_claim(self):
        response={"id":"id", "choices":[{}], "usage":{"completion_tokens":2,
            "prompt_tokens":100,"timings":{"cached_prefix_tokens":90,"prefilled_tokens":10}}}
        validate_response(response)
        response["usage"]["timings"]["prefilled_tokens"]=20
        with self.assertRaises(ValueError):validate_response(response)

if __name__=="__main__":unittest.main()
