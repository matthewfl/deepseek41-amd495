import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualify_agent_prefill as q


def result(start, first, prefill, stamps=None, thinking='reason'):
    return {'started':start, 'payload_times':stamps or [first,first+.1],
            'thinking_times':[first] if thinking else [], 'thinking':thinking, 'text':'answer',
            'terminal_received':True,'usage':{'timings':{'prefill_ms':prefill*1000,'prefilled_tokens':6000}},
            'terminal_output':[{'type':'reasoning','summary':[{'text':thinking}]}]}


class AgentPrefillRegressionTests(unittest.TestCase):
    def test_healthy_overlapping_prompts_pass(self):
        self.assertEqual(q.assess([result(0,10,10),result(0,20,20)],2,100,5),[])

    def test_both_complete_but_ready_tail_waited_for_peer_fails(self):
        errors=q.assess([result(0,40,40),result(0,40.1,40)],2,100,5)
        self.assertTrue(any('prompt-tail starvation' in e for e in errors))

    def test_slow_permanent_row_reduction_fails(self):
        errors=q.assess([result(0,10,10),result(0,100,100)],2,100,5)
        self.assertTrue(any('prefill 60.0' in e for e in errors))

    def test_hidden_thinking_and_long_payload_gaps_fail(self):
        errors=q.assess([result(0,10,10,[10,19],thinking=''),result(0,20,20)],2,100,5)
        self.assertTrue(any('missing incremental thinking' in e for e in errors))
        self.assertTrue(any('payload gap' in e for e in errors))

    def test_thinking_without_visible_answer_fails(self):
        a=result(0,10,10);a['text']=''
        self.assertTrue(any('no visible answer' in e for e in q.assess([a,result(0,20,20)],2,100,5)))

    def test_sequential_requests_do_not_qualify_concurrency(self):
        self.assertTrue(any('active together' in e for e in q.assess(
            [result(0,10,10),result(0,20,20)],1,100,5)))

    def test_heartbeats_and_open_items_are_not_payload(self):
        events=[{'type':'response.created','response':{'id':'fixture'}},
                {'type':'response.output_item.added','output_index':1,'item':{'type':'reasoning'}},
                {'type':'response.reasoning_summary_text.delta','output_index':1,'delta':'reason'},
                {'type':'response.completed','response':{'usage':{},'output':[]}}]
        wire=[b': keepalive\n']+[('data: '+json.dumps(e)+'\n').encode() for e in events]
        with patch.object(q.time,'monotonic',side_effect=[12.,13.]):
            parsed=q.consume(wire,10.)
        self.assertEqual(parsed['payload_times'],[12.])
        self.assertEqual(parsed['thinking'],'reason')

    def test_unopened_reasoning_and_incomplete_stream_fail(self):
        for event in [{'type':'response.reasoning_summary_text.delta','output_index':1,'delta':'x'},
                      {'type':'response.incomplete','response':{}}]:
            with self.assertRaises(RuntimeError):
                q.consume([('data: '+json.dumps(event)+'\n').encode()],0)

    def test_budget_truncation_is_a_valid_qualification_terminal(self):
        event={'type':'response.incomplete','response':{'status':'incomplete',
               'incomplete_details':{'reason':'max_output_tokens'},'usage':{'output_tokens':4}}}
        parsed=q.consume([('data: '+json.dumps(event)+'\n').encode()],0)
        self.assertTrue(parsed['terminal_received'])
        self.assertEqual(parsed['terminal_status'],'incomplete')
        self.assertEqual(parsed['usage']['output_tokens'],4)

    def test_terminal_does_not_substitute_for_incremental_thinking(self):
        a=result(0,10,10);a['thinking_times']=[]
        self.assertTrue(any('incremental thinking' in e for e in q.assess([a,result(0,20,20)],2,100,5)))


if __name__=='__main__': unittest.main()
