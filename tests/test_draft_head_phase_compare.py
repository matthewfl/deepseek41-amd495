import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench'))
from draft_head_phase_compare import prefix_bounds
class BoundsTests(unittest.TestCase):
 def test_changed_first_correct_invalidates_second_target_row(self):
  self.assertEqual(prefix_bounds([7,9],[3,9],[7,8]),(1,2))
 def test_same_first_correct_keeps_second_label(self):
  self.assertEqual(prefix_bounds([3,8],[3,9],[3,8]),(2,2))
 def test_known_wrong_first_is_exact_zero(self):
  self.assertEqual(prefix_bounds([3,9],[3,9],[7,8]),(0,0))
 def test_unknown_target_is_interval(self):
  self.assertEqual(prefix_bounds([3,9],[3,9],[3,None]),(1,2))
if __name__=='__main__':unittest.main()
