#!/usr/bin/env python3
"""Offline fixed-artifact check: is raw32 SROA's one spill inside the K loop?"""
import collections,csv,hashlib,json,pathlib,subprocess
import numpy as np
root=pathlib.Path.home()/'.cache/ds41-runs';cap=root/'iq2-raw32scale-sroa-att';frozen=root/'iq2-raw32scale-sroa-gu-control';ui=cap/'ui_output_agent_49988_dispatch_8';out=root/'iq2-raw32scale-sroa-spill-audit';out.mkdir(exist_ok=True)
code=json.loads((ui/'code.json').read_text())['code'];waves=[json.loads(f.read_text())['wave'] for f in sorted(ui.glob('se*wv*.json'))];lo=min(w['begin'] for w in waves);hi=max(w['end'] for w in waves);n=hi-lo
resident=np.zeros(n+1,np.int16);reload_wait=np.zeros(n+1,np.int16);vmem=np.zeros(n+1,np.int16);lgkm=np.zeros(n+1,np.int16);issues=np.zeros(n,np.bool_);counts=collections.defaultdict(lambda:[0,0,0]);hist=collections.Counter();expected=set();wave_details=[]
for w in waves:
 assert (w['cu'],w['simd'])==(1,0);resident[w['begin']-lo]+=1;resident[w['end']-lo]-=1;expected|={(w['begin'],w['slot'],1),(w['end'],w['slot'],0)};assert sum(d for _,d in w['timeline'])==w['end']-w['begin']
 ins=w['instructions'];assert code[ins[0][4]][5]==0x53cc00 and code[ins[-1][4]][0]=='s_endpgm';assert all(code[x[4]][4]==2 and 0x53cc00<=code[x[4]][5]<0x5477a0 for x in ins)
 wmmas=[i for i,x in enumerate(ins) if 'wmma' in code[x[4]][0]];hist[len(wmmas)]+=1;assert len(wmmas)==5120
 si=[i for i,x in enumerate(ins) if 'scratch_store' in code[x[4]][0]];li=[i for i,x in enumerate(ins) if 'scratch_load' in code[x[4]][0]];assert len(si)==len(li)==1 and si[0]<min(wmmas)<max(wmmas)<li[0]
 for t,cat,stall,dur,idx in ins:
  assert dur>=stall>=0;pc=code[idx][5];z=counts[pc];z[0]+=1;z[1]+=stall;z[2]+=dur;issues[t+stall-lo]=True
  if stall:
   if pc==0x540d2c:reload_wait[t-lo]+=1;reload_wait[t+stall-lo]-=1
   if code[idx][0].startswith('s_waitcnt vmcnt'):vmem[t-lo]+=1;vmem[t+stall-lo]-=1
   if code[idx][0].startswith('s_waitcnt lgkmcnt') or 'wmma' in code[idx][0]:lgkm[t-lo]+=1;lgkm[t+stall-lo]-=1
 wload=next(x for x in ins if code[x[4]][5]==0x540d2c);wave_details.append({'slot':w['slot'],'wave':w['id'],'scratch_store_hits':1,'scratch_load_hits':1,'K_loop_WMMA':5120,'store_precedes_all_WMMA':True,'reload_follows_all_WMMA':True,'reload_wait_first_attempt':wload[0],'reload_wait_successful_issue':wload[0]+wload[2],'reload_wait_stall':wload[2]})
resident=np.cumsum(resident[:-1]);reload_wait=np.cumsum(reload_wait[:-1]);vmem=np.cumsum(vmem[:-1]);lgkm=np.cumsum(lgkm[:-1]);live=resident>0
def summarize(mask):
 edge=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)));pairs=list(zip(edge[::2],edge[1::2]));return {'ticks':int(mask.sum()),'intervals':len(pairs),'longest':sorted([{'begin':int(b+lo),'end':int(e+lo),'ticks':int(e-b)} for b,e in pairs],key=lambda q:q['ticks'],reverse=True)[:8]}
o=json.loads((ui/'occupancy.json').read_text());recorded=set()
for row in o['0']:
 r=dict(zip(o['occupancy_fields'],row))
 if (r['cu'],r['simd'])==(1,0):recorded.add((r['time'],r['wave_id'],r['start']))
assert expected==recorded
stats=list(csv.DictReader((cap/'stats_ui_output_agent_49988_dispatch_8.csv').open()));assert sum(int(x['Hitcount']) for x in stats)==sum(v[0] for v in counts.values())
def section(path,name,prefix):
 dest=out/(prefix+'.'+name);subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.'+name+'='+str(dest),str(path)],check=True,capture_output=True);return dest.read_bytes()
sections={name:section(cap/'candidate_gfx1151_code_object_id_2.out',name,'captured')==section(frozen/'gfx1151.hsaco',name,'frozen') for name in ['text','note']};assert all(sections.values())
pcs=[0x53dff0,0x53e064,0x53ee14,0x540d18,0x540d2c,0x540d30,0x53f3ec,0x53f458,0x53f608]
r={'scope':'Offline only. Selected WGP1/SIMD0, first uniform candidate dispatch8. Shader ticks; realtime frequency0. Cached API/writer schema correspondence validated earlier, exact installed source commit unproven. No crossrun wall attribution.','span_ticks':n,'recorded_target_occupancy_matches_all_observed_waves':True,'observed_waves':len(waves),'WMMA_histogram':dict(hist),'captured_text_note_equal_frozen':sections,'static_resource':{'candidate_logical_VGPR':256,'private_bytes':8,'VGPR_spill_count':1,'baseline_logical_VGPR':253,'baseline_private_bytes':0,'LDS_bytes':55296},'spilled_value':'wm*WTM = ((threadIdx.x>>5)&3)<<5, the epilogue M-row base; stored in prologue, reloaded after all80K64 steps. Not a raw32 scale or K-loop operand.','PCs':{hex(pc):{'instruction':next(c[0] for c in code if c[5]==pc),'hits':counts[pc][0],'decoder_stall_sum':counts[pc][1],'decoder_duration_sum':counts[pc][2]} for pc in pcs},'wave_scratch_lifetimes':wave_details,'scratch_reload_wait_union':summarize(reload_wait>0),'all_currently_resident_in_scratch_reload_wait':summarize(live&(reload_wait==resident)),'all_currently_resident_in_other_vmem_wait':summarize(live&(vmem==resident)&(reload_wait==0)),'all_currently_resident_in_LGKM_or_WMMA_stall':summarize(live&(lgkm==resident)),'no_decoded_successful_issue':summarize(live&~issues),'event_type_counts':dict(collections.Counter(e.get('type') for e in o['events']['0'] if 'type' in e)),'trace_stall_markers_cached_schema':[e for e in o['events']['0'] if e.get('type') in [9,10]],'realtime_frequency':json.loads((ui/'realtime.json').read_text())['metadata']['frequency'],'fixture_differences':['Raw32 capture uses varying synthetic IQ2 weights, BF16 hidden output, candidate WTYPE148, first numerical uniform call after one baseline call.','New weight-reuse paired capture uses repeated-K64 weights, one runtime-arm diagnostic kernel and F32 output; it is not a matched baseline for this old candidate.','Old baseline ATT is another binary/process with baseline-only override and different dispatch/cache history; no fixedclock control.','16MiB old capture buffer versus64MiB new pairedcapture; old trace contains cached-schema TTstall begin/end and DIDTstall events.','Warm matched timing remains uniform1.0177x/hot0.9925x with spillincluded.'],'decision':'No evidence that this once-per-wave epilogue reload masked a large repeated-prefetch benefit. No new no-spill repair or GPU test justified.','metadata_sanity_caveat':'Cached writer duplicates num_insts/num_stitched; separate entry/end/PC/codeobject/WMMA/occupancy/CSV checks used.','sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ui/'code.json',ui/'occupancy.json',cap/'candidate_gfx1151_code_object_id_2.out',frozen/'gfx1151.hsaco',frozen/'gu-control.cu',frozen/'raw32-isa.txt']}}
(out/'analysis.json').write_text(json.dumps(r,indent=2)+'\n');print(out/'analysis.json')
