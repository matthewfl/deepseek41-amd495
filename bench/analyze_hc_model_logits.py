#!/usr/bin/env python3
"""CPU-only full-vocabulary OFF/ON report; no implicit quality allowance."""
import argparse,hashlib,json,pathlib,math,struct
p=argparse.ArgumentParser();p.add_argument('manifest',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();m=json.loads(a.manifest.read_text())
assert m['scope']=='HC_F32_OFF_ON_actual_model_fixed_prefix'
assert m['OFF']['roster_fingerprint']==m['ON']['roster_fingerprint'] and m['OFF']['roster_fingerprint']
assert m['OFF']['model_identity']==m['ON']['model_identity']
assert m['OFF']['DSO_sha256']==m['ON']['DSO_sha256']
assert m['OFF']['eligible_HC_dispatches']==0 and m['ON']['eligible_HC_dispatches']>0
assert m['OFF']['owner_invariants_pass'] and m['ON']['owner_invariants_pass']
def read(path,n):
 b=pathlib.Path(path).read_bytes();assert len(b)==4*n
 v=struct.unpack('<'+'f'*n,b);assert all(math.isfinite(x)for x in v)
 return v,hashlib.sha256(b).hexdigest()
def metrics(r,c,t):
 n=len(r);mr,mc=max(r),max(c);lr=mr+math.log(math.fsum(math.exp(x-mr)for x in r));lc=mc+math.log(math.fsum(math.exp(x-mc)for x in c));ar=max(range(n),key=r.__getitem__);ac=max(range(n),key=c.__getitem__);rp=[math.exp(x-lr)for x in r];cp=[math.exp(x-lc)for x in c];diff=[y-x for x,y in zip(r,c)];shift=math.fsum(diff)/n;mx=max(abs(x-shift)for x in diff);ordered=sorted(r,reverse=True);margin=ordered[0]-ordered[1]
 return {'KL_OFF_ON':math.fsum(pr*((x-lr)-(y-lc))for pr,x,y in zip(rp,r,c)), 'TV':.5*math.fsum(abs(x-y)for x,y in zip(rp,cp)), 'OFF_NLL':lr-r[t],'ON_NLL':lc-c[t],'delta_NLL':(lc-c[t])-(lr-r[t]),'OFF_argmax':ar,'ON_argmax':ac,'top1_same':ar==ac,'OFF_winner_ON_rank':1+sum(x>c[ar]for x in c),'OFF_top1_margin':margin,'centered_maxabs_logit_delta':mx,'constant_logit_shift':shift,'winner_protected_by_2error_bound':margin>2*mx}
rows=[]
for case in m['cases']:
 assert case['prompt_tokens']in [2049,4097] and len(case['forced_token_ids'])==16
 for i,token in enumerate(case['forced_token_ids']):
  n=m['vocab'];assert 0<=token<n
  r,rh=read(case['OFF_prefix']+'-'+str(i)+'.bin',n);c,ch=read(case['ON_prefix']+'-'+str(i)+'.bin',n)
  row={'case':case['name'],'step':i,'teacher_token':token,'OFF_sha256':rh,'ON_sha256':ch,**metrics(r,c,token)}
  assert row['top1_same'] or not row['winner_protected_by_2error_bound'],'inconsistent rank/error computation'
  rows.append(row)
assert len(rows)==32
summary={'rows':32,'top1_agreement':sum(x['top1_same']for x in rows),'mean_KL':math.fsum(x['KL_OFF_ON']for x in rows)/32,'max_KL':max(x['KL_OFF_ON']for x in rows),'mean_delta_NLL':math.fsum(x['delta_NLL']for x in rows)/32,'mean_TV':math.fsum(x['TV']for x in rows)/32,'max_delta_NLL':max(x['delta_NLL']for x in rows),'max_TV':max(x['TV']for x in rows),'max_OFF_winner_ON_rank':max(x['OFF_winner_ON_rank']for x in rows)}
# A policy must be explicitly approved before observation, not inferred here.
verdict='REPORT_ONLY_NO_QUALITY_ALLOWANCE'
if 'predeclared_policy'in m:
 q=m['predeclared_policy'];assert q['approved_before_run']
 criteria={
  'mean_KL':summary['mean_KL']<=q['mean_KL'],
  'max_KL':summary['max_KL']<=q['max_KL'],
  'mean_TV':summary['mean_TV']<=q['mean_TV'],
  'max_TV':summary['max_TV']<=q['max_TV'],
  'mean_NLL_increase':summary['mean_delta_NLL']<=q['mean_NLL_increase'],
  'max_NLL_increase':summary['max_delta_NLL']<=q['max_NLL_increase'],
  'max_reference_winner_rank':summary['max_OFF_winner_ON_rank']<=q['max_reference_winner_rank'],
  'top1_changes_only_small_margin':all(x['top1_same'] or x['OFF_top1_margin']<=q['changed_top1_max_reference_margin']for x in rows)}
 summary['criteria']=criteria
 verdict='PASS_INITIAL_SCREEN' if all(criteria.values()) else 'FAIL_PREDECLARED_SCREEN'

report={'scope':('UNIT_ONLY synthetic logits and explicit fake ownership; no model claim' if m.get('unit_only') else '32 actual-model forced-prefix distributions only; no comprehensive quality or semantic-equivalence claim'),'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),'summary':summary,'verdict':verdict,'rows':rows};a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary),verdict)
