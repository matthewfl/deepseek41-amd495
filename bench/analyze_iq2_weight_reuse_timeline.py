#!/usr/bin/env python3
"""Offline sampled-WGP/SIMD timeline in raw shader-clock ticks; no GPU calls."""
import argparse,collections,hashlib,json,pathlib,subprocess
import numpy as np
p=argparse.ArgumentParser();p.add_argument('capture',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
repo=pathlib.Path('/home/llm-server/.cache/ds41-tools/rocm-systems');commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip();paths=['source/include/rocprofiler-sdk/experimental/thread-trace/trace_decoder_types.h','source/lib/att-tool/wave.cpp','source/lib/att-tool/wstates.cpp','source/lib/att-tool/perfcounter.cpp'];sources={}
for path in paths:
 data=subprocess.check_output(['git','-C',str(repo),'show',commit+':projects/rocprofiler-sdk/'+path]);sources[path]={'sha256':hashlib.sha256(data).hexdigest(),'git_commit':commit}
report={'schema_sources':sources,'source_version_caveat':'Cached sparsegit source layout matches emitted JSON and installed tool symbol names. Exact installed SDK source commit is not established. Definitions used are qualified schema correspondence, not proven binary source identity.','clock':'Raw shader clock ticks; realtime metadata frequency0 prevents a defensible physical-time conversion. Arms have separate origins.','instruction_schema':['first_attempt_time','category','stall','duration','code_index'],'successful_issue':'time+stall; gfx11 execution completion=time+duration. Tick [t,t+1) marked if any decoded successful issue occurs at integer t.','state_schema':{'0':'EMPTY','1':'IDLE','2':'EXEC','3':'WAIT','4':'STALL'},'arms':{},'limits':['Selected target ID1 is WGP1 on gfx11; one SIMD0 only.','Occupancy crosscheck establishes coverage of RECORDED target wave lifetimes, not independent proof no missing hardware events.','Metadata num_insts and num_stitched are copied from same field in cached writer; equality is sanity only.','No decoded successful issue does not imply inactive pipelines: previously issued instructions/memory may still execute.','OtherSIMD VMEM/LDS records do not include all arithmetic/control activity, so no WGP-wide or globalGPU idle conclusion.','WAIT/STALL enums alone do not establish a unique causal resource.','No wave stall durations are summed into device utilization or walltime.']}
plot=[]
def runs(mask):
 edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)));return list(zip(edges[::2].tolist(),edges[1::2].tolist()))
for arm,ui in enumerate(sorted(a.capture.glob('ui_output*'),key=lambda x:int(x.name.rsplit('_',1)[1]))):
 code=json.loads((ui/'code.json').read_text())['code'];waves=[json.loads(f.read_text())['wave'] for f in sorted(ui.glob('se*wv*.json'))];lo=min(w['begin'] for w in waves);hi=max(w['end'] for w in waves);n=hi-lo
 # Difference arrays combine simultaneous intervals, never sum per-wave stall into a time fraction.
 resident=np.zeros(n+1,np.int16);states=np.zeros((5,n+1),np.int16);vmexposed=np.zeros(n+1,np.int16);exposed=np.zeros(n+1,np.int16);issued=np.zeros(n,np.bool_);execution=np.zeros(n+1,np.int16);expected=set();zoom=[];issue_count=0
 for w in waves:
  assert (w['cu'],w['simd'])==(1,0);b=w['begin']-lo;e=w['end']-lo;resident[b]+=1;resident[e]-=1;expected.add((w['begin'],w['slot'],1));expected.add((w['end'],w['slot'],0));cursor=b;segments=[];marks=[]
  for state,duration in w['timeline']:
   assert 0<=state<5 and duration>0;states[state,cursor]+=1;states[state,cursor+duration]-=1;segments.append([cursor,cursor+duration,state]);cursor+=duration
  assert cursor==e
  for t,category,stall,duration,idx in w['instructions']:
   assert duration>=stall>=0;success=t+stall-lo;end=t+duration-lo;assert b<=success<e and end<=e
   issued[success]=True;issue_count+=1
   execution[success]+=1;execution[end]-=1
   op=code[idx][0]
   if stall and op.startswith('s_waitcnt vmcnt'):vmexposed[t-lo]+=1;vmexposed[success]-=1
   if stall and (op.startswith('s_waitcnt lgkmcnt') or 'wmma' in op):exposed[t-lo]+=1;exposed[success]-=1
   if 50000<=success<70000:marks.append([success,op,hex(code[idx][5])])
  zoom.append({'slot':w['slot'],'id':w['id'],'segments':[s for s in segments if s[0]<70000 and s[1]>50000],'successful_issue_marks':marks})
 resident=np.cumsum(resident[:-1]);states=np.cumsum(states[:,:-1],axis=1);exposed=np.cumsum(exposed[:-1]);vmexposed=np.cumsum(vmexposed[:-1]);execution=np.cumsum(execution[:-1]);assert np.array_equal(states.sum(axis=0),resident)
 o=json.loads((ui/'occupancy.json').read_text());fields=o['occupancy_fields'];recorded=set()
 for row in o['0']:
  r=dict(zip(fields,row))
  if (r['cu'],r['simd'])==(1,0):recorded.add((r['time'],r['wave_id'],r['start']))
 assert recorded==expected
 live=resident>0;noissue=live&~issued;all_wait_stall=live&((states[3]+states[4])==resident);all_exposed=live&(exposed==resident);covered_execution=execution>0
 def describe(mask):
  rr=runs(mask);return {'ticks':int(mask.sum()),'intervals':len(rr),'longest32':sorted([{'begin_tick':b+lo,'end_tick_exclusive':e+lo,'ticks':e-b} for b,e in rr],key=lambda x:x['ticks'],reverse=True)[:32]}
 rt=json.loads((ui/'realtime.json').read_text());assert rt['metadata']['frequency']==0
 longest=max(runs(noissue),key=lambda pair:pair[1]-pair[0]);zb=max(0,longest[0]-2000);ze=min(n,max(longest[1]+2000,zb+10000));zoom=[];gap_context=[]
 for w in waves:
  cursor=w['begin']-lo;segments=[];marks=[];before=[];after=[]
  for state,duration in w['timeline']:
   if cursor<ze and cursor+duration>zb:segments.append([cursor,cursor+duration,state])
   cursor+=duration
  for inst in w['instructions']:
   t,category,stall,duration,idx=inst;success=t+stall-lo
   if zb<=success<ze:marks.append([success,code[idx][0],hex(code[idx][5])])
   if success<=longest[0]:before.append(inst)
   elif not after:after.append(inst)
  zoom.append({'slot':w['slot'],'id':w['id'],'segments':segments,'successful_issue_marks':marks})
  if w['begin']-lo<=longest[0]<w['end']-lo:
   gap_context.append({'slot':w['slot'],'wave_id':w['id'],'last_issue_before_gap':{'first_attempt':before[-1][0],'successful_issue':before[-1][0]+before[-1][2],'pc':hex(code[before[-1][4]][5]),'instruction':code[before[-1][4]][0]} if before else None,'next_successful_issue':{'first_attempt':after[0][0],'successful_issue':after[0][0]+after[0][2],'stall':after[0][2],'pc':hex(code[after[0][4]][5]),'instruction':code[after[0][4]][0]} if after else None})
 other_issues=[]
 for f in ui.glob('other_simd*.json'):
  other_issues.extend(x for x in json.loads(f.read_text())['instructions'] if longest[0]+lo<=x[0]<longest[1]+lo)

 r={'dispatch':int(ui.name.rsplit('_',1)[1]),'absolute_tick_origin':lo,'last_tick_exclusive':hi,'span_ticks':n,'recorded_target_occupancy_events':len(recorded),'observed_waves':len(waves),'occupancy_lifetimes_match_all_recorded_target_events':True,'resident_count_tick_histogram':{str(k):int((resident==k).sum()) for k in np.unique(resident)},'decoded_successful_issue_events':issue_count,'ticks_with_successful_issue':int(issued.sum()),'resident_without_decoded_successful_issue':describe(noissue),'resident_without_issue_and_without_any_decoder_execution_interval':describe(noissue&~covered_execution),'longest_issue_free_gap_wave_context':gap_context,'other_SIMD_memory_issues_in_longest_gap':other_issues,'all_resident_explicit_VMEM_preissue_stall':describe(live&(vmexposed==resident)),'all_resident_explicit_memory_or_WMMA_preissue_stall':describe(live&((vmexposed+exposed)==resident)),'all_resident_decoder_WAIT_or_STALL':describe(all_wait_stall),'all_resident_at_explicit_LGKM_or_WMMA_preissue_stall':describe(all_exposed),'no_issue_and_all_resident_explicit_stall':describe(noissue&all_exposed),'realtime_frequency':0,'zoom_relative_ticks':[zb,ze],'wave_json_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ui.glob('se*wv*.json')}}
 report['arms'][str(arm)]=r;plot.append((arm,resident,states,issued,exposed,zoom,zb,ze));(a.output/f'arm{arm}-zoom.json').write_text(json.dumps({'clock':'relative raw shader ticks, not ns/us','origin':lo,'wave_tracks':zoom},separators=(',',':'))+'\n')
# Standalone scientific figure; state bars and actual successful-issue marks share raw tick axis.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
fig,axes=plt.subplots(2,2,figsize=(16,8),gridspec_kw={'width_ratios':[1,2]});colors=['white','#a5a5a5','#3c9d63','#e8ad39','#c34b52']
for arm,resident,states,issued,exposed,zoom,zb,ze in plot:
 ax=axes[arm,0];step=max(1,len(resident)//3000);xs=np.arange(0,len(resident),step);sizes=np.minimum(step,len(resident)-xs);resident_bins=np.add.reduceat(resident,xs)/sizes;exposed_bins=np.add.reduceat(exposed,xs)/sizes;ax.step(xs,resident_bins,where='post',label='mean recorded resident waves/bin');ax.step(xs,exposed_bins,where='post',label='mean LGKM/WMMA stalled waves/bin');ax.set_ylim(-.1,4.5);ax.set_xlabel('Relative raw shader ticks');ax.set_title(f'Arm{arm}: whole sampled SIMD lifetime');ax.legend(fontsize=8)
 ax=axes[arm,1]
 for w in zoom:
  y=w['slot']
  for b,e,state in w['segments']:ax.broken_barh([(max(b,zb),min(e,ze)-max(b,zb))],(y-.34,.65),facecolors=colors[state],edgecolors='none')
  points=[v[0] for v in w['successful_issue_marks']];ax.vlines(points,y+.36,y+.48,color='black',linewidth=.4)
 ax.set_xlim(zb,ze);ax.set_ylim(-.5,4);ax.set_yticks(range(4),[f'slot{x}' for x in range(4)]);ax.set_title(f'Arm{arm}: states + successful issue marks (black)');ax.set_xlabel('Relative raw shader ticks');ax.legend(handles=[Patch(color=colors[i],label=name) for i,name in [(1,'IDLE'),(2,'EXEC'),(3,'WAIT'),(4,'STALL')]],fontsize=8,ncol=4)
fig.suptitle('Observed WGP1/SIMD0 only. Issue-free trace ticks are not global GPU idle. No physical-time conversion.');fig.tight_layout();fig.savefig(a.output/'sampled-timeline.png',dpi=150);plt.close(fig)
(a.output/'timeline-analysis.json').write_text(json.dumps(report,indent=2)+'\n');print(a.output/'timeline-analysis.json')
