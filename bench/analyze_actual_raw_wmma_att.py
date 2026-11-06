#!/usr/bin/env python3
"""Same successful-issue predicate for raw/full/bypass; sampled SIMD envelope only."""
import pathlib,json,numpy as np,collections,hashlib,struct,sys
cache=pathlib.Path.home()/'.cache/ds41-runs';out=cache/'raw-wmma-actual-att-v1';raw=next((out/'capture').glob('ui_output*'));arms=[('actual_raw',raw)]+[(name,ui) for name,ui in zip(['canonical_full','weight_bypass'],sorted((cache/'iq2-weight-reuse-runtime-att-v2/capture').glob('ui_output*'),key=lambda p:int(p.name.rsplit('_',1)[1])))]
destination=out
if len(sys.argv)>1:
 destination=pathlib.Path(sys.argv[1]);warmuis=sorted((destination/'capture').glob('ui_output*'),key=lambda p:int(p.name.rsplit('_',1)[1]));assert len(warmuis)==2;arms +=list(zip(['warm_full','warm_bypass'],warmuis))
def category(op):
 if op.startswith(('global_','flat_','buffer_','s_buffer_')):return 'VMEM'
 if op.startswith(('ds_','ds_read','ds_write')):return 'LDS'
 if 'barrier' in op:return 'barrier'
 if op.startswith('s_wait'):return 'wait'
 if 'wmma' in op:return 'WMMA'
 if op.startswith('v_'):return 'register_VALU'
 return 'scalar_control'
def dist(ds):
 ds=np.asarray(ds,dtype=np.int64);return {'count':len(ds),'quantiles':{str(q):float(np.percentile(ds,q)) for q in [0,50,90,95,99,99.9,100]},'equal17':int(sum(ds==17)),'greater17':int(sum(ds>17)),'greater1000':int(sum(ds>1000)),'histogram':dict(sorted(collections.Counter(map(int,ds)).items()))}
report={'scope':'WGP1/SIMD0 observed traces only; successfulissue=time+stall rawshader ticks; frequency0 prevents calibratedcycles/ns; no globalbusy or physicalutilization','clock_context_limits':'raw cold singlecall207VGPR vs canonical253; LDS55296 both, different scheduling population/work; older full/bypass contexts; even raw17ticks is not a physical issue ceiling','stitch_limit':'numinsts/stitched share writer sourcefield; equality sanity only; entry/end/object/PC/fullWMMA and recordedoccupancy checks remain separate','arms':{}}
for name,ui in arms:
 code=json.loads((ui/'code.json').read_text())['code'];waves=[json.loads(f.read_text())['wave'] for f in sorted(ui.glob('se*wv*.json'))];expected=32768 if name=='actual_raw' else 5120;wm=[];allinst=[];cat_times=collections.defaultdict(list);perwave=[];classified=collections.defaultdict(list);successor=[];events=collections.Counter();recorded=set();lookup={}
 for wi,w in enumerate(waves):
  assert (w['cu'],w['simd'])==(1,0);events[w['begin']]+=1;events[w['end']]-=1;recorded|={(w['begin'],w['slot'],1),(w['end'],w['slot'],0)};inst=w['instructions'];local=[]
  for j,(t,cat,stall,dur,idx) in enumerate(inst):
   success=t+stall;op=code[idx][0];event=(success,wi,j,idx);allinst.append(event);cat_times[category(op)].append(success)
   if 'v_wmma_' in op:
    wm.append((*event,len(local)));local.append(success)
    if j+1<len(inst):nextinst=inst[j+1];successor.append(nextinst[0]+nextinst[2]-success)
  assert len(local)==expected;localds=np.diff(local);perwave.extend(localds.tolist());
  for ordinal,delta in enumerate(localds):classified['stage64' if ordinal%64==63 else 'K16_only' if ordinal%16==15 else 'within16'].append(int(delta))
  events[local[0]]+=0;events[local[-1]]+=0;lookup[wi]=local
 fields=json.loads((ui/'occupancy.json').read_text());occ=set()
 for row in fields['0']:
  v=dict(zip(fields['occupancy_fields'],row))
  if (v['cu'],v['simd'])==(1,0):occ.add((v['time'],v['wave_id'],v['start']))
 assert occ==recorded
 # Maximal intervals with exactly4recorded resident waves AND all4inside their WMMA first/last spans.
 points=sorted(set(events)|{v for ts in lookup.values() for v in [ts[0],ts[-1]]});segments=[]
 for a,b in zip(points,points[1:]):
  resident=[i for i,w in enumerate(waves) if w['begin']<=a<w['end']];core=[i for i in resident if lookup[i][0]<=a<lookup[i][-1]]
  if len(resident)==len(core)==4:
   if segments and segments[-1][1]==a:segments[-1]=(segments[-1][0],b)
   else:segments.append((a,b))
 wm.sort();allinst.sort();times=np.array([x[0] for x in wm],np.int64);ds=np.diff(times);pc=np.array([code[x[3]][5] for x in wm],np.int64);cat_times={k:np.sort(v) for k,v in cat_times.items()};tail=ds>17;extra=np.maximum(ds-17,0);deficit=np.maximum(17-ds,0);intervening={k:np.searchsorted(v,times[1:],'left')-np.searchsorted(v,times[:-1],'right') for k,v in cat_times.items()};group=[]
 for nextpc in np.unique(pc[1:][tail]):
  mask=tail&(pc[1:]==nextpc);group.append({'nextWMMA_PC':hex(int(nextpc)),'gaps':int(mask.sum()),'excess_above17':int(extra[mask].sum()),'largest_delta':int(ds[mask].max()),'intervening_successful_instruction_counts':{k:int(np.maximum(v[mask],0).sum()) for k,v in intervening.items()},'gaps_containing_category':{k:int(sum(v[mask]>0)) for k,v in intervening.items()}})
 group.sort(key=lambda g:g['excess_above17'],reverse=True);top=[];alltimes=np.array([x[0] for x in allinst],np.int64)
 for i in np.argsort(ds)[-16:][::-1]:
  a,b=wm[i],wm[i+1];w=waves[b[1]];inst=w['instructions'];j=b[2];recent=inst[max(0,j-6):j+1];lo=np.searchsorted(alltimes,a[0],'right');first=allinst[lo] if lo<len(allinst) else None
  resident_context=[]
  for ri,rw in enumerate(waves):
   if rw['begin']<=a[0]<rw['end']:
    nextord=int(np.searchsorted(lookup[ri],a[0],side='right'));ni=lookup[ri][nextord] if nextord<len(lookup[ri]) else None;future=[x for x in rw['instructions'] if x[0]+x[2]>a[0]];nearest=future[0] if future else None;stalls=[x for x in rw['instructions'] if x[2] and max(x[0],a[0])<min(x[0]+x[2],b[0])];longest=max(stalls,key=lambda x:min(x[0]+x[2],b[0])-max(x[0],a[0])) if stalls else None;resident_context.append({'next_successful_instruction':{'PC':hex(code[nearest[4]][5]),'op':code[nearest[4]][0],'issue':nearest[0]+nearest[2]} if nearest else None,'longest_preissue_stall_overlap':{'PC':hex(code[longest[4]][5]),'op':code[longest[4]][0],'stall':longest[2],'overlap':min(longest[0]+longest[2],b[0])-max(longest[0],a[0])} if longest else None,'wave_index':ri,'wave_id':rw['id'],'slot':rw['slot'],'nextWMMA_ordinal':nextord if ni else None,'nextWMMA_mod64':nextord%64 if ni else None,'nextWMMA_stage':nextord//64 if ni else None,'nextWMMA_issue':ni,'lifetime_covers_gap':rw['end']>b[0]})
  top.append({'previous_wave_index':a[1],'next_wave_index':b[1],'previousWMMA_ordinal':a[4],'nextWMMA_ordinal':b[4],'resident_nextWMMA_context':resident_context,'delta':int(ds[i]),'previousWMMA_PC':hex(int(pc[i])),'nextWMMA_PC':hex(int(pc[i+1])),'previous_issue':int(a[0]),'next_issue':int(b[0]),'resident_at_previous':sum(v['begin']<=a[0]<v['end'] for v in waves),'resident_at_next':sum(v['begin']<=b[0]<v['end'] for v in waves),'first_instruction_after_previousWMMA':{'issue':first[0],'PC':hex(code[first[3]][5]),'op':code[first[3]][0]} if first else None,'intervening_counts':{k:int(max(0,v[i])) for k,v in intervening.items()},'nextwave_last6_instructions_and_nextWMMA':[{'issue':x[0]+x[2],'stall':x[2],'PC':hex(code[x[4]][5]),'op':code[x[4]][0]} for x in recent]})
 phase=collections.Counter();phase_excess=collections.Counter()
 for i in np.flatnonzero(ds>1000):
  ta,tb=int(times[i]),int(times[i+1]);resident=[ri for ri,w in enumerate(waves) if w['begin']<=ta<w['end']];stable=len(resident)==4 and all(waves[ri]['end']>tb for ri in resident) and not any(ta<w['begin']<tb for w in waves)
  if not stable:key='not_stable4resident'
  else:
   ns=[int(np.searchsorted(lookup[ri],ta,side='right')) for ri in resident]
   if any(n>=len(lookup[ri]) for n,ri in zip(ns,resident)):key='stable4_some_finished_WMMA'
   elif all(n%64==0 for n in ns):key='stable4_all_stage64_sameK' if len(set(n//64 for n in ns))==1 else 'stable4_all_stage64_differentK'
   elif all(n%16==0 for n in ns):key='stable4_all_K16boundary'
   else:key='stable4_mixed_intragroup'
  phase[key]+=1;phase_excess[key]+=int(extra[i])
 matched=[];matchedwave=[]
 for a,b in segments:
  ts=times[(times>=a)&(times<b)];matched.extend(np.diff(ts).tolist())
  for local in lookup.values():ts=np.array(local);ts=ts[(ts>=a)&(ts<b)];matchedwave.extend(np.diff(ts).tolist())
 rt=json.loads((ui/'realtime.json').read_text());assert rt['metadata']['frequency']==0;envelope=int(times[-1]-times[0]);assert envelope==17*len(ds)+int(extra.sum())-int(deficit.sum())
 report['arms'][name]={'UI':str(ui),'observed_complete_waves':len(waves),'WMMA_per_wave':expected,'recorded_occupancy_events_match':len(recorded),'resident_max_observed':max(sum(w['begin']<=t<w['end'] for w in waves) for t in points),'WMMA_events':len(wm),'WMMA_envelope_first_last_ticks':[int(times[0]),int(times[-1])],'WMMA_envelope_ticks':envelope,'baseline17_times_Nminus1':17*len(ds),'positive_excess_ticks':int(extra.sum()),'negative_deficit_ticks':int(deficit.sum()),'pooled_consecutive_WMMA_delta':dist(ds),'perwave_consecutive_WMMA_delta':dist(perwave),'perwave_ordinal_boundary_delta':{k:dist(v) for k,v in classified.items()},'pooled_gaps_over1000_phase_context':dict(phase),'pooled_gaps_over1000_excess17_by_phase':dict(phase_excess),'perwave_WMMA_to_next_decoded_instruction_delta':dist(successor),'matched4resident_allcore_intervals':segments,'matched4resident_pooled_delta':dist(matched),'matched4resident_perwave_delta':dist(matchedwave),'nextWMMA_PC_tailgroups':group,'largest_gaps':top,'frequency':0,'code_json_sha256':hashlib.sha256((ui/'code.json').read_bytes()).hexdigest()}
def elf_sections(path):
 data=path.read_bytes();off=struct.unpack_from('<Q',data,40)[0];size,count,names=struct.unpack_from('<HHH',data,58);headers=[struct.unpack_from('<IIQQQQIIQQ',data,off+i*size) for i in range(count)];ns=headers[names];strings=data[ns[4]:ns[4]+ns[5]];return {strings[h[0]:].split(b'\0',1)[0].decode():data[h[4]:h[4]+h[5]] for h in headers if h[1]!=8}
captured=elf_sections(out/'capture/actual-raw_gfx1151_code_object_id_2.out');frozen=elf_sections(cache/'raw-wmma-actual-numerical-v1/probe-hip-amdgcn-amd-amdhsa-gfx1151.out');report['captured_codeobject_sections']={}
for section in ['.text','.note']:
 assert captured[section]==frozen[section];report['captured_codeobject_sections'][section]={'bytes':len(captured[section]),'sha256':hashlib.sha256(captured[section]).hexdigest(),'equals_frozen':True}
report['raw_capture_sha256']=hashlib.sha256(next((out/'capture').glob('*.att')).read_bytes()).hexdigest();report['capture_bytes']=next((out/'capture').glob('*.att')).stat().st_size
(destination/'cadence-analysis.json').write_text(json.dumps(report,indent=2)+'\n')
for name,r in report['arms'].items():print(name,{k:r[k] for k in ['observed_complete_waves','WMMA_envelope_ticks','baseline17_times_Nminus1','positive_excess_ticks','negative_deficit_ticks']},'matched_pooled',r['matched4resident_pooled_delta']['quantiles'],'groups',r['nextWMMA_PC_tailgroups'][:1])
