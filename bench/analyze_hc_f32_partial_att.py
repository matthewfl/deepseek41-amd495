#!/usr/bin/env python3
"""Offline complete HC partial waves/readiness; no clock or utilization model."""
import pathlib,json,csv,re,collections,statistics,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-partial-att-v1';plan=json.load(open(p/'plan.json'));ui=next((p/'capture').glob('ui_output*'));code=json.load(open(ui/'code.json'))['code'];obj=code[0][4];assert code[0][5]==0x1a00
F=lambda op:bool(re.search(r'\bv_(?:dual_)?fma',op))
def stats(v):
 v=sorted(v);return {'n':len(v),'min':v[0],'median':statistics.median(v),'p90':v[int(.9*(len(v)-1))],'p99':v[int(.99*(len(v)-1))],'max':v[-1]}
complete=[];rejected={};mix=collections.Counter();wait=collections.defaultdict(lambda:{'hits':0,'stall':0,'links':collections.Counter()});gap=collections.defaultdict(list);stage=[];all_pc=collections.Counter();barrier_sites=collections.defaultdict(lambda:{"hits":0,"raw_stall_sum":0,"raw_duration_sum":0})
for f in sorted(ui.glob('se*wv*.json')):
 d=json.load(open(f));w=d['wave'];ins=w['instructions'];why=[]
 if not ins or any(x[4]>=len(code)for x in ins):rejected[f.name]=['missing/unknown instructions'];continue
 decoded=[code[x[4]]for x in ins];fm=[x for x in ins if F(code[x[4]][0])];ops=sum(len(re.findall(r'\bv_(?:dual_)?fma',code[x[4]][0]))for x in fm);barriers=sum(x[0].startswith('s_barrier')for x in decoded)
 if decoded[0][5]!=0x1a00:why.append('missing_entry')
 if decoded[-1][0].strip()!='s_endpgm':why.append('missing_endpgm')
 if any(x[4]!=obj or not(0x1a00<=x[5]<0x3040)for x in decoded):why.append('PC/codeobject_scope')
 if len(fm)!=2480 or ops!=2560 or barriers!=20:why.append('FMA/barrier_count')
 issues=[x[0]+x[2]for x in ins]
 if any(b<a for a,b in zip(issues,issues[1:]))or ins[0][0]<w['begin']or issues[-1]>w['end']or w['end']-w['begin']!=d['duration']or any(x[2]<0 or x[3]<0 for x in ins):why.append('timestamp_consistency')
 if d['num_insts']!=d['num_stitched']or d['num_insts']!=len(ins):why.append('metadata_count_sanity')
 if why:rejected[f.name]=why;continue
 complete.append({'file':f.name,'begin':w['begin'],'end':w['end'],'cu':w['cu'],'simd':w['simd'],'slot':w['slot'],'FMAentries':len(fm),'FMAoperations':ops,'barriers':barriers})
 for n,(a,b)in enumerate(zip(fm,fm[1:])):
  kind='stage_boundary'if n%248==247 else'inner_iteration_boundary'if n%31==30 else'SS_to_dot'if n%31==7 else'within_SS'if n%31<7 else'within_dot'
  gap[kind].append(b[0]+b[2]-a[0]-a[2])
 for s in range(9):stage.append(fm[(s+1)*248][0]+fm[(s+1)*248][2]-fm[s*248][0]-fm[s*248][2])
 links=collections.defaultdict(set)
 for dest,producers in w.get('waitcnt',[]):
  for producer,_ in producers:links[dest].add(producer);wait[dest]['links'][code[producer][0]]+=1
 for x,c in zip(ins,decoded):
  op=c[0];all_pc[x[4]]+=1
  cat='FMA'if F(op)else'wait'if op.startswith('s_wait')else'barrier'if op.startswith('s_barrier')else'VMEM_load'if op.startswith(('global_load','flat_load','buffer_load'))else'VMEM_store'if op.startswith(('global_store','flat_store','buffer_store'))else'global_cache_invalidate'if op.startswith('buffer_gl0_inv')else'SMEM_load'if op.startswith('s_load')else'LDS_shuffle'if op.startswith(('ds_bpermute','ds_swizzle'))else'LDS_load'if op.startswith(('ds_load','ds_read'))else'LDS_store'if op.startswith(('ds_store','ds_write'))else'other_VALU'if op.startswith('v_')else'SALU_other';mix[cat]+=1
  if op.startswith('s_wait'):
   z=wait[x[4]];z['hits']+=1;z['stall']+=x[2]
  if op.startswith('s_barrier'):
   b=barrier_sites[hex(c[5])];b['hits']+=1;b['raw_stall_sum']+=x[2];b['raw_duration_sum']+=x[3]
assert len(complete)==200 and not rejected
rows=list(csv.DictReader(open(p/'capture/hc-partial_kernel_trace.csv')));hits=[x for x in rows if x['Kernel_Name']=='hc_f32_partial'];assert len(hits)==265 and hits[0]['Dispatch_Id']=='15';assert all(int(hits[0][x])==v for x,v in [('Grid_Size_X',65536),('Grid_Size_Y',8),('Workgroup_Size_X',256),('LDS_Block_Size',8192),('Scratch_Size',0)])
raw=next((p/'capture').glob('*.att'));assert raw.stat().st_size<67108864;log=(p/'gdb.log').read_text();bad=[s for s in log.splitlines()if re.search(r'Wave incomplete|cutoff|trace.*(overflow|lost)|dropped.*trace',s,re.I)];assert not bad;assert 'ALL_CHECKS_PASS F32_RMS_DOT_splitK8 no_production_change'in log and 'exited normally'in log
module=p/f'capture/hc-partial_gfx1151_code_object_id_{obj}.out';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();assert sha(module)==plan['module']['sha256']
top=[{'PC':hex(code[i][5]),'instruction':code[i][0],'hits':v['hits'],'raw_stall_sum':v['stall'],'raw_stall_per_hit':v['stall']/v['hits'],'producer_links':dict(v['links'])}for i,v in sorted(wait.items(),key=lambda x:x[1]['stall'],reverse=True)]
result={'integrity':'PASS independent scope/FMA/barrier/timestamp checks; no cutoff/overflow','execution':json.load(open(p/'run-result.json')),'matching_invocations':265,'selected_ordinal':1,'selected_dispatch':15,'raw_ATT_bytes':raw.stat().st_size,'module_byteidentity':True,'codeobject':obj,'complete_waves':len(complete),'rejected_waves':rejected,'sample_cu_histogram':dict(collections.Counter(x['cu']for x in complete)),'sample_simd_histogram':dict(collections.Counter(x['simd']for x in complete)),'instruction_entry_mix':dict(mix),'entry_mix_per_FMAoperation':{k:v/(len(complete)*2560)for k,v in mix.items()},'FMA_successor_issue_delta_raw_ticks':{k:stats(v)for k,v in gap.items()},'first_FMA_to_next_stage_first_FMA_raw_ticks':stats(stage),'wait_sites':top,'barrier_instruction_fields':dict(barrier_sites),'wave_inventory':complete,'scope':'One selectedCU1/SIMD0 amplitude1 candidate dispatch; issue=time+stall. No calibratedcycles/unitbusy/globalidle/perfgain. Raw wait fields overlap acrosswaves; SDKproducerlink occurrences indicate readiness, not additivecausal latency. numinsts=numstitched is sanity only, not independent stitching completeness. ATT fixture timings are not a new performance result.','pins':{str(f):sha(f)for f in [p/'plan.json',p/'gdb.log',module,raw,ui/'code.json']}}
(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k]for k in ['integrity','complete_waves','instruction_entry_mix','FMA_successor_issue_delta_raw_ticks','first_FMA_to_next_stage_first_FMA_raw_ticks']},indent=2));print(json.dumps(top[:5],indent=2))
