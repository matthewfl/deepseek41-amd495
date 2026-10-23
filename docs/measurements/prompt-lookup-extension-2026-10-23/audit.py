"""CPU-only extension; consumes existing token IDs, never retokenizes text."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

BASE=Path('/home/llm-server/.cache/ds41-runs')
prior=Path(__file__).parents[1]/'prompt-lookup-2026-10-23/audit.py'
spec=importlib.util.spec_from_file_location('prior_lookup_audit',prior)
audit_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit_module)
CMP=re.compile(r'\[ds4-spec-cmp\] step=(\d+) pos=(\d+) draft=\[([^]]+)\] tgt=\[([^]]+)\] acc=(\d+)')
SUMMARY=re.compile(r'\[ds4-spec-summary\] (.*)')


def reconstruct(rows):
    """First seed is unknown; retain only accepted candidates and first rejection/bonus."""
    if not rows or rows[0]['step']!=0:return None
    output=[-1];starts=[];base=rows[0]['pos']
    for r in rows:
        if r['step']!=len(starts) or r['pos']-base!=len(output)-1:return None
        accepted=r['acc']-1
        if not 0<=accepted<=len(r['draft']) or r['acc']>len(r['target']):return None
        if any(x<0 for x in r['draft'][:accepted]) or any(x<0 for x in r['target'][:r['acc']]):return None
        if r['draft'][:accepted]!=r['target'][:accepted]:return None
        starts.append({'pending_index':len(output)-1,'accepted':accepted})
        output.extend(r['draft'][:accepted]);output.append(r['target'][accepted])
    return output,starts


def condensed(prompt,output,policies,q,starts=None,partial=False):
    result=[]
    for lo,hi in policies:
        a=audit_module.audit(prompt,output,lo,hi,q)
        # A partial log ending is NOT the true request budget. Do not score a
        # width unless its whole candidate horizon has observed target IDs.
        decisions=[d for d in a['decisions'] if not partial or (d['pending_index']>0 and d['pending_index']+q<len(output))]
        hits=[d for d in decisions if d['proposed']]
        r={'nmin':lo,'nmax':hi,'q':q,'scored_positions':len(decisions),'hit_positions':len(hits),'accepted_prefix_sum_on_hits':sum(d['accepted']for d in hits),'offered_on_hits':sum(d['proposed']for d in hits),'zero_accept_hits':sum(d['accepted']==0 for d in hits)}
        if starts is not None:
            by={d['pending_index']:d for d in decisions};seen=[(s,by[s['pending_index']])for s in starts if s['pending_index']in by];hit=[(s,dict(d, accepted=min(d['accepted'],s.get('proposed',q-1)),proposed=min(d['proposed'],s.get('proposed',q-1))))for s,d in seen if d['proposed'] and s.get('proposed',q-1)>0]
            r['observed_mtp_starts']={'scored':len(seen),'hits_potential_calls_skipped':len(hit),'lookup_accepted_on_hits':sum(d['accepted']for s,d in hit),'mtp_accepted_on_hits':sum(s['accepted']for s,d in hit),'lookup_worse_hit_rounds':sum(d['accepted']<s['accepted']for s,d in hit)}
        result.append(r)
    return result


def self_test():
    rows=[{'step':0,'pos':100,'draft':[10,20,-1],'target':[11,999,888,-1],'acc':1},
          {'step':1,'pos':101,'draft':[12,13,-1],'target':[12,13,14,-1],'acc':3}]
    assert reconstruct(rows)==([-1,11,12,13,14],[{'pending_index':0,'accepted':0},{'pending_index':1,'accepted':2}])
    rows[0]['target'][1:3]=[777,666]  # Uncommitted future rows must be ignored.
    assert reconstruct(rows)[0]==[-1,11,12,13,14]
    rows[1]['pos']=102;assert reconstruct(rows) is None
    a=audit_module.audit([1,2,7,8],[1,2,9,9,0],2,2,3)
    b=audit_module.audit([1,2,7,8],[1,2,7,8,0],2,2,3)
    assert a['decisions'][1]['match_start']==b['decisions'][1]['match_start']==0
    assert a['decisions'][1]['accepted']==0 and b['decisions'][1]['accepted']==2


def main():
    self_test()
    native=json.load(open(BASE/'decode17-current-kernel-settings-grid/input.json'))
    assert native['exact_cold_prefix_preserved'] and native['cold_native_tokens']==65536
    source=json.load(open(native['source_http_results']))
    cold_messages=next(x['request_messages']for x in source['requests']if x['label']=='cold64k')
    grid_path=BASE/'decode17-current-kernel-settings-grid/results.json'
    input_path=BASE/'decode17-current-kernel-settings-grid/input.json'
    grid=json.load(open(grid_path))
    assert grid['strict_greedy'] and grid['execution_completed']
    assert grid['input_sha256']==hashlib.sha256(input_path.read_bytes()).hexdigest()
    policies=[(n,n)for n in range(2,9)]+[(2,8),(3,8),(4,8)]
    report={'method':'Causal latest prior occurrence; longest suffix chosen without future labels. Future exact tokens used only for scoring.','limits':['All available qualifying runs use the same systems-notebook benchmark family; multiple runs are not independent diverse workloads.','Normal cmp logging covers only first8rounds; unknown first seed is sentinel -1 and excluded from scoring.','Only exact-equal raw cold request_messages receive native65536prompt IDs. Continuations use output-only history because their full native prompt IDs are unavailable.','No retokenization; no future continuation prompt attached to cold context.','Same-start MTP overlap is not online hybrid simulation; choosing lookup changes future boundaries.'],'full_grid_streams':[],'log_windows':[],'skipped_logs':[]}
    unique={}
    for c in grid['cases']:
        key=tuple(c['tokens']);unique.setdefault(key,[]).append(c)
    for tokens,cases in unique.items():
        streams={'modes':[c['mode']for c in cases],'output_tokens':len(tokens),'token_sha256':hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),'q3':condensed(native['tokens'],tokens,policies,3),'q5':condensed(native['tokens'],tokens,[(2,8),(3,8),(4,8)],5),'actual_round_overlaps':[]}
        for c in cases:
            q=int(c['settings']['width']);starts=[];pos=0
            for r in c['rounds']:starts.append({'pending_index':pos,'accepted':r['accepted'],'proposed':r['proposed']});pos+=r['outputs']
            streams['actual_round_overlaps'].append({'mode':c['mode'],'rounds':len(starts),'decode_s':c['decode_s'],'policies':condensed(native['tokens'],tokens,[(2,8),(3,8),(4,8)],q,starts)})
        report['full_grid_streams'].append(streams)
    # Bounded set of recent terminal normal runs; never open the active run.
    names=['decode17-normal-eager-replay-q3-v1','decode17-normal-eager-replay-q3-v2','decode17-normal-arena-fixed-q4-final','decode17-normal-arena-no-unused-q8-q4','decode17-q4-arena-kernel-profile','decode17-q3-exact-replay-router-pinned-profile-v1']
    for name in names:
        p=BASE/name
        if not(p/'results.json').exists():continue
        record=json.load(open(p/'results.json'))
        if not record.get('finished_utc') or not record.get('passed') or record.get('mode')!='exact' or record.get('minimum_probability_ratio',1)!=1:
            report['skipped_logs'].append(name);continue
        pending=[]
        for line in (p/'gdb.log').read_text().splitlines():
            m=CMP.search(line)
            if m:
                step,pos,draft,target,acc=m.groups();pending.append({'step':int(step),'pos':int(pos),'draft':list(map(int,draft.split())),'target':list(map(int,target.split())),'acc':int(acc)})
            m=SUMMARY.search(line)
            if not m:continue
            f=dict(re.findall(r'(\w+)=([^ ]+)',m[1]));rows=pending;pending=[]
            if 'begin_monotonic_ns'not in f:continue
            matched=[c for c in record['cases']if c['begin']['monotonic_ns']<=int(f['begin_monotonic_ns'])<=int(f['end_monotonic_ns'])<=c['end']['monotonic_ns']]
            if len(matched)!=1:continue
            request=next(r for r in record['requests']if r['label']==matched[0]['name']);rebuilt=reconstruct(rows)
            if not rebuilt:continue
            output,starts=rebuilt;cold=request['request_messages']==cold_messages
            prompt=native['tokens'][:65536]if cold else []
            report['log_windows'].append({'run':name,'request':request['label'],'history':'exact_native_cold_prompt'if cold else 'observed_output_only','known_target_tokens':len(output)-1,'logged_rounds':len(starts),'actual_prompt_tokens':request['actual_prompt_tokens'],'policy_q':record['spec_width_cap'],'policies':condensed(prompt,output,policies,record['spec_width_cap'],starts,True)})
    files=[prior,grid_path,input_path,Path(native['source_http_results'])]+[BASE/w['run']/'gdb.log'for w in report['log_windows']]
    report['provenance_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in set(files)}
    destination=Path(__file__).with_name('summary.json');destination.write_text(json.dumps(report,indent=2)+'\n');print(destination)

if __name__=='__main__':main()
