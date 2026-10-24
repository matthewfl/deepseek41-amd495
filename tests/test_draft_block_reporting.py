import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from qualify_speculation import draft_block_evidence, draft_block_profile_supported

class DraftBlockReporting(unittest.TestCase):
    def log(self, block=3, forwards=7, q_cap=3):
        return (f'[ds4-draft-block] requested={block} checkpoint=5 effective={block} q_cap={q_cap} qualified=1 immutable_weights=1\n'
                f'[ds4-draft-block-summary] checkpoint=5 effective={block} q_cap={q_cap} forwards={forwards}\n')
    def test_actual_execution(self):
        for block in (2,3,4,5):
            self.assertTrue(draft_block_evidence(self.log(block),block)['executed'])
    def test_supported_fixed_or_paired_profiles(self):
        for adaptive in (0,1):
            for confidence in (0,1):
                self.assertEqual(draft_block_profile_supported(3,adaptive,confidence,1.0),
                                 adaptive == confidence)
        for width in (2,4,5):
            self.assertFalse(draft_block_profile_supported(width,1,1,1.0))
        self.assertFalse(draft_block_profile_supported(3,1,1,0.99))
    def test_only_fixed_or_paired_block_three_extends_to_width_four(self):
        for block in (2,3,4,5):
            for adaptive in (0,1):
                for confidence in (0,1):
                    self.assertEqual(draft_block_profile_supported(4,adaptive,confidence,1.0,block),
                                     block == 3 and adaptive == confidence)
        self.assertFalse(draft_block_profile_supported(4,1,1,0.99,3))
        for width in (1,2,5):
            self.assertFalse(draft_block_profile_supported(width,1,1,1.0,3))
    def test_width_four_requires_actual_matching_execution(self):
        self.assertTrue(draft_block_evidence(self.log(q_cap=4),3,4)['executed'])
        for log in ('', self.log(), self.log(q_cap=4,forwards=0),
                    self.log(q_cap=4).replace('forwards=7','forwards=bad'),
                    self.log(block=2,q_cap=4),self.log(q_cap=4)+self.log()):
            self.assertTrue(draft_block_evidence(log,3,4)['requested_but_not_executed'])
        self.assertFalse(draft_block_evidence(self.log(q_cap=4),0,4)['executed'])
    def test_no_flag_is_not_execution(self):
        self.assertFalse(draft_block_evidence('',0)['requested_but_not_executed'])
        self.assertFalse(draft_block_evidence(self.log(),0)['executed'])
    def test_reject_incomplete_wrong_zero_and_conflicting_rows(self):
        for log in ('', self.log(forwards=0), self.log(4),
                    self.log().replace('forwards=7','forwards=bad'),
                    self.log().replace('q_cap=3','q_cap=2'),
                    self.log().replace('immutable_weights=1','immutable_weights=0'),
                    self.log()+self.log(4)):
            self.assertTrue(draft_block_evidence(log,3)['requested_but_not_executed'])
    def test_config_only_supports_warmup_but_not_terminal(self):
        r=draft_block_evidence(self.log().splitlines()[0],3)
        self.assertTrue(r['configured']);self.assertFalse(r['executed'])

if __name__=='__main__':unittest.main()
