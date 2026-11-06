#!/usr/bin/env python3
"""Analyze one frozen corrected F32 HC run; no GPU calls."""
import pathlib,json,re,statistics,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-dot-production-v5';log=(p/'gdb.log').read_text();rows=[{'complete':int(c),'arm':int(a),'calls':32,'event_ms':float(e),'CPU_batch_ms':float(w),'CPU_mean_ms':float(m)}for c,a,e,w,m in re.findall(r'WINDOW complete([01]) arm([01]) calls32 event_ms(\S+) CPU_batch_ms(\S+) CPU_mean_ms(\S+)',log)];assert len(rows)==16
summary={}
for complete in [0,1]:
 r=[x for x in rows if x['complete']==complete];assert [x['arm']for x in r]==[0,1,1,0]*2
 med=[statistics.median(x['event_ms']for x in r if x['arm']==a)for a in [0,1]];wall=[statistics.median(x['CPU_mean_ms']for x in r if x['arm']==a)for a in [0,1]]
 paired=[statistics.mean(x['event_ms']for x in r[b:b+4]if x['arm']==0)/statistics.mean(x['event_ms']for x in r[b:b+4]if x['arm']==1)for b in [0,4]]
 summary['complete_HCpre'if complete else'RMS_plus_mix']={'median_event_ms':med,'median_CPU_ms':wall,'event_baseline_over_candidate':med[0]/med[1],'CPU_baseline_over_candidate':wall[0]/wall[1],'paired_round_ratios':paired}
assert 'ALL_CHECKS_PASS F32_RMS_DOT_splitK8 no_production_change'in log and 'exited normally'in log
files=[p/'gdb.log',p/'run-plan.json',p/'fixture',p/'hc_f32_rms_dot.o',p/'reference-mix.f32',p/'candidate-mix.f32',p/'partials.f32']
result={'scope':'actual blk0 F32 HC weights; deterministic synthetic2048 residual rows; fixedT8/256/splitK8; no production change','execution':json.load(open(p/'run-result.json')),'original_handle':77612,'inferior':601732,'baseline':'canonical PREC_DEFAULT F32 norm+Sgemm, unchanged saved production env','candidate':'same exact deviceobject as initialdiagnostic; allF32 sum/dot factor-after-dot','all_pre_post_numerical_extreme_capture_guard_immutable_refund_pass':True,'comparison':'notbitexact; original fulloutput NMSE1e-10/maxabs2e-4max(1,maxsignal) thresholds unchanged','normal_mix_NMSE':6.54162458836e-12,'normal_split_NMSE':9.86804549014e-15,'FP64_spots_per_scale':128,'scales':[1,1e-6,1e8],'normal_FP64_NMSE':{'baseline':8.64881722048e-12,'candidate':4.032094557e-14},'summary':summary,'windows':rows,'component_stage_aim_2x_met':summary['RMS_plus_mix']['event_baseline_over_candidate']>=2,'complete_scope':'same196608Bmixcopy inbotharms + unchangedSinkhorn/split and explicit PREVIOUS-pre collapse; no attention/FFN/fullPREP','workspace_snapshot_after_capture':{'partial_bytes':1638400,'bank_used':726044672,'bank_physical':457609216,'scope':'snapshot not highwater; finalused0assert passed'},'pins':{str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in files}}
(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))
