#!/usr/bin/env python3
"""Mock transport only: no HTTP sockets/model/GPU."""
import json
import re
import check_sessions_http as c
class Fake:
    def __init__(self,corrupt=False):self.calls=0;self.cancelled=0;self.corrupt=corrupt
    def get(self,path):return {'body':{'backend':{'owner':{'published':int(self.calls>=4)}}}}
    def chat(self,req):
        self.calls+=1;system=req['messages'][0]['content'];code=re.search(r'(?:code is )(\S+)\.',system)
        code=code.group(1)
        if self.corrupt and self.calls==5:code='wrong-other-session'
        assert req['max_tokens']==32 and req['chat_template_kwargs']['enable_thinking']==False
        cached=50 if len(req['messages'])>2 else 0
        return {'answer':json.dumps({'code':code},indent=self.calls%2),'finish_reason':'stop',
                'usage':{'prompt_tokens':100,'prompt_tokens_details':{'cached_tokens':cached}}}
    def cancel_probe(self,model):self.cancelled+=1;return {'status':'closed_after_first_content_delta'}
f=Fake();saved=[]
r=c.exercise(f,'model',2,True,{},lambda x:saved.append(len(x['cases'])),0,True)
assert r['semantic_counts']=={'passed':7,'failed':0,'unscored':0}
assert f.cancelled==1 and r['publication_observation']=='observed_expert_publication_during_test'
assert r['cached_update_observation']=='observed_for_at_least_one_session'
assert next(x for x in r['cases'] if x['id']=='0-return')['cached_update_observation']=='observed_cached_reuse_across_publication'
assert r['cache_checks']['observed_cached_prefix_and_new_suffix']==4
assert saved[-1]==7 and r['complete']
bad=c.exercise(Fake(True),'model',2,True,{})
assert bad['semantic_counts']['failed']==1
assert c.cache_check({'usage':{}},'immediate',True).startswith('unscored')
zero={'usage':{'prompt_tokens':100,'prompt_tokens_details':{'cached_tokens':0}}}
assert c.cache_check(zero,'interleaved',False).startswith('unscored')
assert c.cache_check(zero,'interleaved',True).startswith('failed')
assert c.plan(4)[-1]['id']=='3-return'
print('PASS mock1/2/4 scenario generation, semantic nonce isolation (no token agreement), cached-prefix/new-suffix counters, capacity-inconclusive handling, observed-publication counters, cancellation-after-retention and fresh recovery; no network/model/GPU')
class FakeGenerated(Fake):
    def chat(self,req):
        row=super().chat(req);prompt=100+15*(len(req['messages'])-2)
        row['usage']={'prompt_tokens':prompt,'prompt_tokens_details':{'cached_tokens':prompt-20 if len(req['messages'])>2 else 0},
                      'timings':{'agent_turn_cache_hit':len(req['messages'])>2}}
        return row
full=c.exercise(FakeGenerated(),'model',2,True,{},expect_generated_turn=True)
assert full['generated_turn_checks']['observed_reuse_beyond_previous_prompt']==4
partial=c.exercise(Fake(),'model',2,True,{},expect_generated_turn=True)
assert partial['generated_turn_checks']['failed_generated_answer_not_reused']==4
print('PASS generated-answer reuse gate rejects ancestor-only prefix hits and requires agent-turn evidence beyond previous prompt')
