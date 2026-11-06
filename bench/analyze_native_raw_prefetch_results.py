#!/usr/bin/env python3
"""Whole-event ABBA and separately instrumented native stage timings."""
import csv,hashlib,json,pathlib,statistics,subprocess
root=pathlib.Path.home()/'.cache/ds41-runs';out={}
for folder in ['native-raw-prefetch-big-only','native-raw-prefetch-big-only-48']:
 p=root/folder;j=json.loads((p/'results.json').read_text());groups={}
 for x in j:
  q=x['name'].split('-')[0];arm=x['name'].split('-')[-1]
  for r in x['rows']:groups.setdefault((q,r['roster']),{}).setdefault(arm,[]).append(float(r['packed8192_ms']))
 timings={q+'_'+roster:{'raw':v,'baseline_ms':statistics.median(v['baseline']),'candidate_ms':statistics.median(v['candidate']),'speedup':statistics.median(v['baseline'])/statistics.median(v['candidate'])}for(q,roster),v in groups.items()}
 out[folder]={'unprofiled_whole_event_ABBA':timings,'fullhidden_final_crosslibrary_exact':True,'processes':len(j),'FP64_spots':json.loads((p/'FP64-spots.json').read_text())}
p=root/'native-raw-prefetch-big-only-48';traces={}
for arm in ['baseline','candidate']:
 d=p/(arm+'-trace');kernels=list(csv.DictReader((d/'stages_kernel_trace.csv').open()));markers=[r for r in csv.DictReader((d/'stages_marker_api_trace.csv').open())if 'mode=packed8192' in r['Function']];assert len(markers)==3;rows=[]
 for m in markers:
  lo,hi=int(m['Start_Timestamp']),int(m['End_Timestamp']);ks=[k for k in kernels if lo<=int(k['Start_Timestamp']) and int(k['End_Timestamp'])<=hi];stages={}
  for k in ks:
   name=k['Kernel_Name'];cat='nativeGU_BIG'if'ds41_bulk_native_gate_up<128,'in name else'nativeGU_SMALL'if'ds41_bulk_native_gate_up<64,'in name else'nativeDown'if'ds41_bulk_native_project<2,'in name else'compactGU'if'mmb_routed_glu_kernel<'in name else'compactDown'if'mmb_routed_kernel<'in name else'other'
   t=stages.setdefault(cat,{'dispatches':0,'ms':0});t['dispatches']+=1;t['ms']+=(int(k['End_Timestamp'])-int(k['Start_Timestamp']))/1e6
  rows.append({'marker':m['Function'],'instrumented_gpu_sum_ms':sum(v['ms']for v in stages.values()),'stages':stages})
 traces[arm]=rows
out['instrumented_marker_scoped_stages']=traces
out['limits']='Unprofiled whole event primary; two processes/arm per roster, drift remains. Instrumented kernel sums are separate single-window profiler observations, NOT unprofiled perstage time/production saving. Native1 minority-route results are not decisive. No servingTPS/admission/quality claim.'
(root/'native-raw-prefetch-big-only-48/summary.json').write_text(json.dumps(out,indent=2)+'\n')
for arm,rows in traces.items():
 print(arm,[(x['marker'],x['stages'].get('nativeGU_BIG'),x['stages'].get('nativeGU_SMALL'))for x in rows])
