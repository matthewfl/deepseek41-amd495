#!/usr/bin/env python3
"""Bounded UNIT_ONLY synthetic metric/policy checks; never accesses GPU/model."""
import tempfile,pathlib,json,math,struct,subprocess,sys
r=pathlib.Path(__file__).resolve().parent
policy={'approved_before_run':True,'mean_KL':1e-4,'max_KL':1e-3,'mean_TV':.002,'max_TV':.01,'mean_NLL_increase':.002,'max_NLL_increase':.02,'max_reference_winner_rank':2,'changed_top1_max_reference_margin':.01}
with tempfile.TemporaryDirectory(prefix='hc-logits-UNIT-')as raw:
 p=pathlib.Path(raw);cases=[]
 for name,n in [('systems2049',2049),('science4097',4097)]:cases.append({'name':name,'prompt_tokens':n,'forced_token_ids':[0]*16,'OFF_prefix':str(p/(name+'OFF')),'ON_prefix':str(p/(name+'ON'))})
 m={'scope':'HC_F32_OFF_ON_actual_model_fixed_prefix','unit_only':True,'vocab':3,'OFF':{'roster_fingerprint':'UNIT_FAKE','model_identity':'UNIT_FAKE','DSO_sha256':'UNIT_FAKE','eligible_HC_dispatches':0,'owner_invariants_pass':True},'ON':{'roster_fingerprint':'UNIT_FAKE','model_identity':'UNIT_FAKE','DSO_sha256':'UNIT_FAKE','eligible_HC_dispatches':1,'owner_invariants_pass':True},'cases':cases,'predeclared_policy':policy};(p/'manifest.json').write_text(json.dumps(m));ref=[math.log(.5),math.log(.3),math.log(.2)];results={}
 for mode,cand in [('identical',ref),('constant_offset',[x+3 for x in ref]),('analytic_rankflip',[math.log(.3),math.log(.5),math.log(.2)]),('rank3',[math.log(.1),math.log(.3),math.log(.6)])]:
  for c in cases:
   for i in range(16):
    for arm,v in [('OFF',ref),('ON',cand)]:pathlib.Path(c[arm+'_prefix']+'-'+str(i)+'.bin').write_bytes(struct.pack('<3f',*v))
  subprocess.run([sys.executable,str(r/'analyze_hc_model_logits.py'),str(p/'manifest.json'),'--output',str(p/'result.json')],check=True,stdout=subprocess.DEVNULL);z=json.load(open(p/'result.json'));s=z['summary'];assert len(s['criteria'])==8
  if mode in ['identical','constant_offset']:assert z['verdict']=='PASS_INITIAL_SCREEN'and s['mean_KL']<1e-12 and s['mean_TV']<1e-7 and abs(s['mean_delta_NLL'])<1e-6 and s['top1_agreement']==32
  else:assert z['verdict']=='FAIL_PREDECLARED_SCREEN'and not s['criteria']['top1_changes_only_small_margin']
  if mode=='analytic_rankflip':assert abs(s['mean_KL']-.2*math.log(5/3))<1e-7 and abs(s['mean_TV']-.2)<1e-7
  if mode=='rank3':assert not s['criteria']['max_reference_winner_rank']
  results[mode]=z
 print(json.dumps({'scope':'UNIT_ONLY no model/GPU; fake ownership manifest explicit','all_checks_passed':True,'results':results},indent=2))
