"""Run with CONFIDENCE_CONTROLLER_REPLAY pointing to the pure C++ runner."""
import os,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench'))
from confidence_controller_replay import run
@unittest.skipUnless(os.environ.get('CONFIDENCE_CONTROLLER_REPLAY'),'runner binary required')
class ControllerReplayTests(unittest.TestCase):
 def test_unoffered_depth_and_future_labels_hidden(self):
  binary=Path(os.environ['CONFIDENCE_CONTROLLER_REPLAY'])
  # p2=0 selects q2. Its unoffered second-candidate label must never affect
  # calibration or the following decision.
  rows=[dict(probabilities=[.9,0.],accepted=1),dict(probabilities=[.9,.5],accepted=0)]
  a=run(binary,rows,[120,144]);rows[0]['accepted']=2
  b=run(binary,rows,[120,144]);self.assertEqual(a[0]['q'],2);self.assertEqual(a,b)
  rows[1]['accepted']=2;c=run(binary,rows,[120,144])
  self.assertEqual(b[0],c[0]);self.assertEqual(b[1]['q'],c[1]['q'])
 def test_reset_is_independent_request(self):
  binary=Path(os.environ['CONFIDENCE_CONTROLLER_REPLAY'])
  rows=[dict(probabilities=[.9,.4],accepted=0)]*10
  a=run(binary,rows,[120,144],reset=(5,));b=run(binary,rows[:5],[120,144])
  self.assertEqual(a[:5],b);self.assertEqual(a[5:],b)
if __name__=='__main__':unittest.main()
