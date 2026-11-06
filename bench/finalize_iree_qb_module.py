#!/usr/bin/env python3
"""Offline fixed-control qualification and paired timing receipt."""
import pathlib,json,re,statistics,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/iree-qb-compile-v2/run-v1';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();r=json.load(open(p/'run-result.json'));plan=json.load(open(p/'plan.json'));assert r['exit']==0 and r['reason']=='normal'and r['native_maps_pass']and r['pins_before_after_equal']and not r['telemetry_errors'];assert all(sha(f)==h for f,h in plan['pins'].items());s=(p/'gdb.log').read_text();assert 'exited normally'in s and 'PASS IREE_QB_MODULE'in s;assert s.count('NUMERICAL phasebefore_timing PASS')==s.count('NUMERICAL phaseafter_timing PASS')==1
full=[]
for x in re.finditer(r'FULL name(\S+) elements(\d+) finite1 signal(\d+) nmse([\deE.+-]+) maxabs([\deE.+-]+) unequal(\d+)',s):
 name,n,signal,nmse,ma,neq=x.groups();assert int(n)==67108864 and int(signal)>0 and float(nmse)<1e-7;full.append(dict(name=name,elements=int(n),signal=int(signal),nmse=float(nmse),maxabs=float(ma),unequal=int(neq)))
assert len(full)==6 and full[:3]==full[3:];spots=re.findall(r'FP64 name(\S+) spots64 canonicalBF16maxabs([\deE.+-]+)',s);assert len(spots)==5 and all(float(v)<=1e-3 for n,v in spots);ims=re.findall(r'IMMUTABLE name(\w+) words(\d+) fnv([0-9a-f]+) exact1',s);assert len(ims)==4 and ims[:2]==ims[2:]
rows=[]
for m in re.finditer(r'WINDOW round(\d+) order(\d+) arm(\d+) calls(\d+) eventmean_ms([\d.]+) active_ms([\d.]+) cpuwall_ms([\d.]+)',s):
 a,b,c,d,e,f,g=m.groups();assert float(f)>=1000;rows.append(dict(round=int(a),order=int(b),arm=int(c),calls=int(d),eventmean_ms=float(e),active_ms=float(f),cpuwall_ms=float(g)))
assert len(rows)==8;rounds=[]
for rr in range(2):
 b=statistics.mean(x['eventmean_ms']for x in rows if x['round']==rr and x['arm']==0);c=statistics.mean(x['eventmean_ms']for x in rows if x['round']==rr and x['arm']==1);rounds.append({'round':rr,'baseline_ms':b,'candidate_ms':c,'baseline_over_candidate':b/c,'baseline_TFLOPs':171.79869184/b,'candidate_TFLOPs':171.79869184/c,'material_1p20_gate':b/c>=1.2})
meds={}
for arm in [0,1]:
 v=statistics.median(x['eventmean_ms']for x in rows if x['arm']==arm);meds[str(arm)]={'median_event_ms':v,'useful_TFLOPs':171.79869184/v}
result={'scope':'One defaultIREE3.13.0denseQ_BpureBF16GEMM, notVM/engine/MXFP8/fullPREP/universalcompilerverdict','original_session':13100,'run_result':r,'operation_GFLOPs':171.79869184,'median':meds,'rounds':rounds,'windows':rows,'numerical_pre_post':full,'FP64_spots':spots,'immutable_inputs':ims,'verdict':'NUMERICAL_PASS_MATERIAL_GATE_FAIL','no_bitexact_claim':True,'no_integration_or_new_variant':True,'pins':plan['pins'],'receipt_sha256':{str(f):sha(f)for f in [p/'plan.json',p/'gdb.log',p/'run-result.json',p/'actual-loaded-maps.txt',p/'gpu-metrics.jsonl']},'telemetry_full264B_samples':sum(1 for l in open(p/'gpu-metrics.jsonl')),'caveats':['Compilerdefaulttwo-stageTileAndFuse only; noautotuningtested.','PureBF16input/weight/outputedge; MXFP8decode/F32graphrestore nottimed.','FulloutputsarefiniteandpasspredeclaredCKthresholds, butnotbitexact; maxabs/mismatchcountsretained.','No power/frequency causal normalization or fullmodelTPSprojection.']}
(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'verdict':result['verdict'],'medians':meds,'rounds':rounds},indent=2))
