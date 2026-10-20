#!/usr/bin/env python3
"""Manual sequential session retention test, NOT simultaneous-generation fairness.
Default only prints a plan. No model/server launch; HTTP requires --run-http.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import urllib.error
from export_official import atomic_json
from screen import score

CODES=('amber-73','cobalt-29','maple-46','violet-18')

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def plan(sessions):
    rows=[]
    for s in range(sessions):
        rows.extend([{'id':f'{s}-start','session':s,'kind':'start'},
                     {'id':f'{s}-immediate','session':s,'kind':'immediate'}])
    rows.extend({'id':f'{s}-return','session':s,'kind':'interleaved' if sessions>1 else 'immediate'}
                for s in range(sessions))
    return rows


class Http:
    def __init__(self,base,timeout):
        self.base=base.rstrip('/');self.timeout=timeout;self.deadline=time.monotonic()+600
    def remaining_timeout(self):
        remaining=self.deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('overall600second qualification deadline')
        return min(self.timeout,remaining)
    def get(self,path):
        try:
            with urllib.request.urlopen(self.base+path,timeout=self.remaining_timeout()) as r:
                return {'http_status':r.status,'body':json.loads(r.read(1<<20))}
        except (OSError,ValueError) as e:return {'error':str(e)}
    def chat(self,request):
        started=time.monotonic();data=json.dumps(request).encode()
        try:
            req=urllib.request.Request(self.base+'/v1/chat/completions',data,{'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=self.remaining_timeout()) as r:
                raw=r.read((1<<20)+1);status=r.status
            if len(raw)>1<<20:raise ValueError('response over1MiB')
            value=json.loads(raw);choice=value['choices'][0]
            return {'http_status':status,'raw_response':raw.decode(),'answer':choice['message'].get('content'),
                    'finish_reason':choice.get('finish_reason'),'response_model':value.get('model'),
                    'usage':value.get('usage',{}),'wall_seconds':time.monotonic()-started}
        except urllib.error.HTTPError as e:return {'http_status':e.code,'raw_response':e.read(1<<20).decode(errors='replace'),'error':str(e)}
        except (OSError,ValueError,KeyError,IndexError,TypeError) as e:return {'error':str(e)}
    def cancel_probe(self,model):
        request={'model':model,'messages':[{'role':'user','content':'List the integers from1 through100, separated by commas.'}],
                 'temperature':0,'max_tokens':96,'stream':True,'chat_template_kwargs':{'enable_thinking':False}}
        req=urllib.request.Request(self.base+'/v1/chat/completions',json.dumps(request).encode(),
            {'Content-Type':'application/json','Connection':'close'})
        raw=[];started=time.monotonic();status='no_content_observed'
        try:
            with urllib.request.urlopen(req,timeout=self.remaining_timeout()) as r:
                while sum(map(len,raw))<65536:
                    self.remaining_timeout()
                    line=r.readline(65536-sum(map(len,raw)))
                    if not line:break
                    raw.append(line.decode(errors='replace'))
                    if not line.startswith(b'data:'):continue
                    payload=line[5:].strip()
                    if payload==b'[DONE]':status='finished_before_close';break
                    value=json.loads(payload)
                    if any(c.get('delta',{}).get('content') for c in value.get('choices',[])):
                        status='closed_after_first_content_delta';break
        except (OSError,ValueError) as e:status='probe_error:'+str(e)
        return {'request':request,'status':status,'raw_sse_prefix':raw,'wall_seconds':time.monotonic()-started,
                'scope':'Client closed stream; actual server cancellation must also be checked in server log.'}


def counter(metrics):
    value=metrics.get('body',{}).get('backend',{}).get('owner',{}).get('published')
    return value if type(value) is int else None


def cache_check(row,kind,expect_interleaved):
    if row.get('error') or row.get('finish_reason')=='length':return 'unscored_request_failed_or_truncated'
    details=row.get('usage',{});cached=details.get('prompt_tokens_details',{}).get('cached_tokens');total=details.get('prompt_tokens')
    if type(cached) is not int or type(total) is not int:return 'unscored_missing_cached_token_counters'
    if cached<0 or cached>total:return 'failed_invalid_cached_token_counters'
    if kind=='start':return 'recorded_initial_request'
    if cached>0 and cached<total:return 'observed_cached_prefix_and_new_suffix'
    if kind=='interleaved' and not expect_interleaved:return 'unscored_interleaved_retention_not_required_or_capacity_limited'
    return 'failed_expected_cached_prefix_and_new_suffix'


def exercise(http,model,sessions,expect_interleaved,identity,persist=lambda report:None,
             idle_seconds=0,cancel=False,sleep=time.sleep,expect_generated_turn=False):
    scenario=plan(sessions);histories={};rows=[];session_publications={};previous_prompts={}
    report={'schema':1,'scope':'Sequential session continuation only; NOT fair2/4 active GPU generation.',
            'identity':identity,'identity_scope':'Caller declared, not independently verified by HTTP',
            'scenario':scenario,'scenario_sha256':fingerprint(scenario),'cases':rows,
            'initial_metrics':http.get('/metrics'),'initial_props':http.get('/props')}
    for index,item in enumerate(scenario):
        s=item['session'];code=CODES[s]
        if item['kind']=='start':
            histories[s]=[{'role':'system','content':f'This conversation code is {code}. When asked, return only a JSON object with the key code and this exact value. Other conversation codes are unrelated.'}]
        if item['id'].endswith('-return') and index==2*sessions:
            if idle_seconds:sleep(idle_seconds)
        histories[s].append({'role':'user','content':'What is this conversation code? Return only the JSON object.'})
        request={'model':model,'messages':[dict(x) for x in histories[s]],'temperature':0,'max_tokens':32,
                 'stream':False,'chat_template_kwargs':{'enable_thinking':False}}
        result=http.chat(request)
        evaluation=({'status':'unscored','reason':'transport_or_output_limit'}
            if result.get('error') or result.get('finish_reason')=='length'
            else score(result.get('answer'),{'code':code}))
        row=dict(item,request=request,request_sha256=fingerprint(request),expected_code=code,
                 evaluation=evaluation,**result)
        row['cache_check']=cache_check(result,item['kind'],expect_interleaved)
        usage=result.get('usage',{});cached=usage.get('prompt_tokens_details',{}).get('cached_tokens')
        previous_prompt=previous_prompts.get(s)
        row['previous_prompt_tokens']=previous_prompt
        row['generated_turn_check']='not_required' if not expect_generated_turn else 'initial_request'
        if expect_generated_turn and item['kind']!='start':
            if result.get('error') or type(previous_prompt) is not int or type(cached) is not int:
                row['generated_turn_check']='unscored_missing_successful_request_or_counters'
            elif usage.get('timings',{}).get('agent_turn_cache_hit') is True and cached>previous_prompt:
                row['generated_turn_check']='observed_reuse_beyond_previous_prompt'
            else:
                row['generated_turn_check']='failed_generated_answer_not_reused'
        if type(usage.get('prompt_tokens')) is int:previous_prompts[s]=usage['prompt_tokens']
        row['metrics_after']=http.get('/metrics')
        previous=session_publications.get(s);current=counter(row['metrics_after'])
        row['session_publication_counter_before']=previous
        row['cached_update_observation']=('observed_cached_reuse_across_publication'
            if previous is not None and current is not None and current>previous
               and row['cache_check']=='observed_cached_prefix_and_new_suffix'
            else 'unscored_no_cached_reuse_across_observed_publication')
        session_publications[s]=current;rows.append(row)
        if isinstance(result.get('answer'),str) and not result.get('error'):
            # Replay exactly the observed assistant content; no token/string
            # comparison with another precision's answer is imposed.
            histories[s].append({'role':'assistant','content':result['answer']})
        persist(report)
    if cancel:
        # Do not let a third cancellation probe evict the A/B checkpoints before
        # their retention check. Probe cancellation only after that dimension.
        report['cancellation_probe']=http.cancel_probe(model)
        recovery={'model':model,'messages':[{'role':'system','content':'This recovery conversation code is recovery-52.'},
            {'role':'user','content':'Return only {"code":"recovery-52"}.'}],
            'temperature':0,'max_tokens':32,'stream':False,'chat_template_kwargs':{'enable_thinking':False}}
        result=http.chat(recovery)
        evaluation=({'status':'unscored','reason':'transport_or_output_limit'} if result.get('error') or result.get('finish_reason')=='length'
            else score(result.get('answer'),{'code':'recovery-52'}))
        rows.append(dict(id='post-cancel-recovery',kind='start',request=recovery,
            request_sha256=fingerprint(recovery),evaluation=evaluation,
            cache_check=cache_check(result,'start',False),metrics_after=http.get('/metrics'),**result))
    report['final_metrics']=http.get('/metrics')
    observed=[counter(m) for m in [report['initial_metrics']]+[r['metrics_after'] for r in rows]+[report['final_metrics']]]
    observed=[n for n in observed if n is not None];report['publication_counter_observations']=observed
    report['publication_observation']=('unscored_publication_counter_reset' if any(b<a for a,b in zip(observed,observed[1:]))
        else 'observed_expert_publication_during_test' if len(observed)>=2 and observed[-1]>observed[0]
        else 'unscored_no_expert_publication_observed')
    report['cached_update_observation']=('observed_for_at_least_one_session'
        if any(r.get('cached_update_observation')=='observed_cached_reuse_across_publication' for r in rows)
        else 'unscored_no_cached_reuse_spanned_observed_publication')
    report['semantic_counts']={status:sum(r['evaluation']['status']==status for r in rows) for status in ('passed','failed','unscored')}
    report['cache_checks']={status:sum(r['cache_check']==status for r in rows) for status in sorted({r['cache_check'] for r in rows})}
    report['generated_turn_checks']={status:sum(r.get('generated_turn_check')==status for r in rows)
        for status in sorted({r['generated_turn_check'] for r in rows if 'generated_turn_check' in r})}
    report['complete']=True;persist(report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-http',action='store_true')
    p.add_argument('--base-url',default='http://127.0.0.1:8080');p.add_argument('--model',default='ds41-native')
    p.add_argument('--sessions',type=int,choices=(1,2,4),default=2)
    p.add_argument('--expect-interleaved-cache',action='store_true');p.add_argument('--cancel-probe',action='store_true')
    p.add_argument('--expect-generated-turn-cache',action='store_true')
    p.add_argument('--idle-seconds',type=float,default=0);p.add_argument('--timeout',type=float,default=60)
    p.add_argument('--identity',type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
    if not 0<=args.idle_seconds<=60:p.error('idle window must be0..60seconds')
    if not 0<args.timeout<=60:p.error('request timeout must bepositive and<=60seconds')
    if not args.run_http:print(json.dumps({'scope':'PLAN ONLY, no network/model/GPU','scenario':plan(args.sessions)},indent=2));return
    if not args.identity or not args.output:p.error('--run-http requires --identity and --output')
    if args.output.exists():p.error('output already exists')
    identity=json.loads(args.identity.read_text())
    def persist(report):
        report['checker_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        atomic_json(args.output,report)
    result=exercise(Http(args.base_url,args.timeout),args.model,args.sessions,args.expect_interleaved_cache,identity,
                    persist,args.idle_seconds,args.cancel_probe,expect_generated_turn=args.expect_generated_turn_cache)
    print(json.dumps({k:result[k] for k in ('semantic_counts','cache_checks','generated_turn_checks','publication_observation','cached_update_observation')}))
if __name__=='__main__':main()
