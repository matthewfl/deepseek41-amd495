#!/usr/bin/env python3
"""Validate fixed palette ATT and classify explicitly linked wait instructions."""
import argparse,collections,csv,hashlib,json,pathlib,re,statistics
from elftools.elf.elffile import ELFFile
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();c=p/'capture';plan=json.loads((p/'plan.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((p/'execution.json').read_text())['returncode']==0
for f,h in plan['pins'].items():assert sha(pathlib.Path(f))==h
rows=list(csv.DictReader((c/'q2-palette_kernel_trace.csv').open()));objects={int(re.search(r'id_(\d+)',f.name)[1]):f for f in c.glob('*code_object*.out')};host=pathlib.Path.home()/'.cache/ds41-runs/q2-quad-palette-host-v1';results=[]
def category(op):
 return 'LDS_shuffle'if op.startswith(('ds_bpermute','ds_swizzle'))else'LDS'if op.startswith('ds_')else'VMEM'if op.startswith(('flat_','global_','buffer_'))else'SMEM'if op.startswith('s_load')else'other'
def summary(v):
 return {'count':len(v),'min':min(v),'median':statistics.median(v),'max':max(v),'sum':sum(v)}if v else None
for role,needle in [('baseline','mmb_routed_kernel<128, 128, 32, 64, 42, false>'),('candidate','q2_quad_palette_routed_kernel<128, 128, 32, 64, 42, false>')]:
 matches=[r for r in rows if needle in r['Kernel_Name']];assert len(matches)==2;row=matches[0];ui,=list(c.glob('*ui_output*_dispatch_'+row['Dispatch_Id']));code=json.loads((ui/'code.json').read_text())['code'];expected=sha(host/(role+'.hsaco'));obj,=[i for i,f in objects.items()if sha(f)==expected]
 with objects[obj].open('rb')as f:
  elf=ELFFile(f);symbols=[t for t in elf.get_section_by_name('.symtab').iter_symbols()if t['st_info']['type']=='STT_FUNC' and ('q2_quad_palette_routed_kernel'if role=='candidate'else'17mmb_routed_kernel')in t.name and 'ILi128ELi128ELi32ELi64ELi42ELb0EE'in t.name];bounds={(t['st_value'],t['st_size'])for t in symbols};(entry,size),=bounds
 mix=collections.Counter();waits=collections.defaultdict(list);unresolved=collections.Counter();sites=collections.defaultdict(list);frontiers=[];durations=[];real=[];sentinel=[]
 for f in sorted(ui.glob('se*wv*.json')):
  d=json.loads(f.read_text());w=d['wave'];ins=w['instructions'];ops=[code[x[4]][0]for x in ins]
  assert d['num_insts']==d['num_stitched'] and code[ins[0][4]][5]==entry and ops[-1]=='s_endpgm'
  assert all(code[x[4]][4]==obj and entry<=code[x[4]][5]<entry+size for x in ins)
  assert w['cu']==1 and w['simd']==0 and all(w['begin']<=x[0]+x[2]<=w['end'] and x[2]>=0 for x in ins)
  assert all(a[0]+a[2]<=b[0]+b[2]for a,b in zip(ins,ins[1:]))
  mm=[x[0]+x[2]for x,o in zip(ins,ops)if 'wmma'in o]
  if not mm:sentinel.append(f.name);continue
  assert len(mm)==1152;real.append(f.name);durations.append(w['end']-w['begin']);frontiers.extend(mm[i]-mm[i-1]for i in range(32,len(mm),32))
  bycode=collections.defaultdict(list)
  for x,o in zip(ins,ops):
   bycode[x[4]].append(x)
   key='WMMA'if 'wmma'in o else'RNE_add3'if o.startswith('v_add3_u32')and'0x7fff'in o else'other_VALU'if o.startswith('v_')else category(o)if category(o)!='other'else'wait'if o.startswith('s_wait')else'barrier'if o.startswith('s_barrier')else'SALU_control'
   mix[key]+=1
   if o.startswith('s_wait'):sites[(code[x[4]][5],o)].append(x[2])
  # JSON waitcnt keys and producer keys index code.json, NOT the dynamic
  # instruction array. Match per-PC occurrence order only when counts close.
  links=collections.defaultdict(list)
  for key,sources in w['waitcnt']:links[key].append(sources)
  for key,lists in links.items():
   assert code[key][0].startswith('s_wait')
   if len(lists)!=len(bycode[key]):
    unresolved[hex(code[key][5])]+=len(bycode[key]);continue
   for instruction,sources in zip(bycode[key],lists):
    assert all(0<=source<len(code)and iteration==0 for source,iteration in sources)
    classes='+'.join(sorted({category(code[source][0])for source,_ in sources}));assert classes and 'other'not in classes
    waits[classes].append(instruction[2])
 assert real
 results.append({'role':role,'selected_first_matching_ordinal':1,'all_matching_dispatch_ids':[r['Dispatch_Id']for r in matches],'selected_dispatch_id':row['Dispatch_Id'],'selected_kernel':row['Kernel_Name'],'module_sha256':expected,'complete_real_waves':len(real),'complete_sentinel_waves':len(sentinel),'real_wave_files':real,'excluded_waves':[],'instruction_entries_per_real_wave':{k:v/len(real)for k,v in mix.items()},'wave_lifetime_raw_ticks':summary(durations),'K64_frontier_raw_ticks':summary(frontiers),'matched_linked_waits':{k:summary(v)for k,v in waits.items()},'linked_waits_with_unresolved_occurrence_mapping_by_PC':dict(unresolved),'largest_wait_sites':[{'PC':hex(pc),'op':o,'stall_field_raw_ticks':summary(v)}for(pc,o),v in sorted(sites.items(),key=lambda kv:sum(kv[1]),reverse=True)[:15]],'code_json_sha256':sha(ui/'code.json')})
raw={f.name:f.stat().st_size for f in c.glob('*.att')};assert len(raw)==2 and all(v<67108864 for v in raw.values())
log=(p/'capture-driver.log').read_text();assert 'exited normally'in log and 'PASS fixed_Q2_down q128 modenumerical'in log and log.count('NUMERICAL_PASS')==2
warnings=[l for l in log.splitlines()if re.search(r'overflow|truncat|dropped|unknown|unsupported|Wave incomplete',l,re.I)];assert not warnings,warnings
maps=(p/'loaded-runtime-maps.txt').read_text()
for path in ['/opt/rocm/lib/libamdhip64.so.7.2.53211','/opt/rocm/lib/libhsa-runtime64.so.1.18.0']:assert path in maps
out={'status':'PASS both named first dispatches; all observed waves complete and correct module/function scoped','raw_ATT_bytes':raw,'warnings':warnings,'native_runtime_maps_verified':True,'numerical_and_owner_oracles_pass':True,'dispatches':results,'scope':'One CU1/SIMD0 per cold numerical dispatch. Raw shader ticks, no frequency conversion. Different wave populations; not matched per-wave latency or global utilization. Wait stall fields overlap among waves and are not additive wall time or exclusive producer latency. A code-PC with unequal wait-link/event occurrence counts is excluded from linked-wait classification.'}
(p/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':out['status'],'dispatches':[{k:r[k]for k in ['role','complete_real_waves','complete_sentinel_waves','instruction_entries_per_real_wave','linked_waits_with_unresolved_occurrence_mapping_by_PC']}for r in results]},indent=2))
