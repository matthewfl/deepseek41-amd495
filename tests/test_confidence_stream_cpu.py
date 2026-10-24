import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench'))
from confidence_stream_cpu import request_rounds, evaluate

class TraceTests(unittest.TestCase):
    def trace(self,request=7):
        return '\n'.join([
            '[ds4-spec-token] out=0 step=0 slot=1 token=20',
            '[ds4-spec-token] out=1 step=0 slot=2 token=30 bonus',
            '[ds4-spec-cmp] step=0 pos=100 draft=[20 99 0] tgt=[20 30 0 0] acc=2',
            '[ds4-spec-token] out=2 step=1 slot=1 token=40 bonus',
            '[ds4-spec-token] out=3 step=2 slot=1 token=50 bonus',
            f'[ds4-spec-summary] request={request} start_pos=100 steps=3 generated=4 ok=1 stop_requested=0'])
    def test_request_position_and_censor(self):
        _,r=request_rounds(self.trace(6)+'\n'+self.trace(),7)
        self.assertEqual([v['position'] for v in r],[100,102])
        self.assertEqual([v['accepted'] for v in r],[1,0])
        self.assertEqual(r[1]['seed'],30)
        self.assertIsNone(r[1]['proposal1']) # Never replace rejected proposal by target bonus.
        self.assertEqual(r[0]['proposal1'],20)
    def test_incomplete_rejected(self):
        for text in (self.trace().replace(' token=40 bonus',' token=40'),
                     self.trace().replace('out=2','out=9'),
                     self.trace().replace('step=0 pos=100','step=0 pos=101'),
                     self.trace().replace('ok=1','ok=0')):
            with self.assertRaises(ValueError):request_rounds(text,7)
    def test_heldout_labels_never_fit_threshold(self):
        rows=[dict(probabilities=[.1,.2],accepted=0),dict(probabilities=[.9,.9],accepted=2)]*2
        first=evaluate(rows,{1:1.,2:1.,3:1.2},(1,2,3))
        rows[2]=dict(probabilities=[.1,.2],accepted=2)
        rows[3]=dict(probabilities=[.9,None],accepted=0)
        second=evaluate(rows,{1:1.,2:1.,3:1.2},(1,2,3))
        self.assertEqual(first['thresholds'],second['thresholds'])
        self.assertEqual(second['missing_p2'],1)
if __name__=='__main__':unittest.main()
