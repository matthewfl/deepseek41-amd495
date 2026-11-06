#!/usr/bin/env python3
"""Offline integrity and complete-real-wave instruction census; no GPU calls."""
import argparse,collections,csv,hashlib,json,pathlib,re
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path);a=p.parse_args();d=a.artifact;c=d/'capture'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
plan=json.loads((d/'plan.json').read_text());execution=json.loads((d/'capture-execution.json').read_text())
rows=list(csv.DictReader((c/'current-gu-big_kernel_trace.csv').open()));matches=[r for r in rows if 'mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>' in r['Kernel_Name']]
assert len(matches)==18
selected=matches[17];dispatch=selected['Dispatch_Id'];uis=list(c.glob(f'ui_output_agent_*_dispatch_{dispatch}'));assert len(uis)==1
ui=uis[0];code=json.loads((ui/'code.json').read_text())['code'];real=[];sentinel=[];other=[];mix=collections.Counter();pcs=collections.Counter();wmma=0;wait_hits=collections.Counter();wait_stalls=collections.Counter();frontier=collections.Counter()
for f in sorted(ui.glob('se*.json')):
 j=json.loads(f.read_text());ins=j['wave']['instructions'];ops=[code[x[4]][0] for x in ins];n=sum('wmma' in op for op in ops)
 assert all(code[x[4]][4]==14 for x in ins)
 complete=ops[0].startswith('s_load_b64') and ops[-1]=='s_endpgm'
 rec={'file':f.name,'wmma':n,'complete':complete,'instructions':len(ins)}
 if complete and n==5120:
  real.append(rec)
  for wait,producers in j['wave'].get('waitcnt',[]):
   for producer,_ in producers:
    op=code[producer][0];frontier['LDS' if op.startswith(('ds_load','ds_read','ds_store','ds_write')) else 'VMEM' if op.startswith(('flat_','global_')) else 'scalar_load' if op.startswith('s_load') else 'other']+=1
  for x,op in zip(ins,ops):
   key=('WMMA' if 'wmma' in op else 'wait_barrier' if 'wait' in op or 'barrier' in op else 'VMEM_load' if ('load' in op and op.startswith(('flat_','global_','s_buffer_'))) else 'LDS_read' if op.startswith(('ds_read','ds_load')) else 'LDS_write' if op.startswith(('ds_write','ds_store')) else 'other_VALU' if op.startswith('v_') else 'SALU_control_other')
   mix[key]+=1;wmma+=key=='WMMA';pcs[x[4]]+=x[2]
   if 'waitcnt' in op:
    group=('VMEM_LGKM_combined' if 'vmcnt' in op and 'lgkmcnt' in op else 'VMEM' if 'vmcnt' in op else 'LDS_scalar_memory_LGKM' if 'lgkmcnt' in op else 'VMEM_store' if 'vscnt' in op else 'other');wait_hits[group]+=1;wait_stalls[group]+=x[2]
 elif complete and n==0:sentinel.append(rec)
 else:other.append(rec)
assert real and not other
obj=c/'current-gu-big_gfx1151_code_object_id_14.out';assert sha(obj)==plan['current_deviceobject_sha256']
log=(d/'capture-driver.log').read_text();warnings=[s for s in log.splitlines() if re.search(r'overflow|truncat|dropped|unknown|error',s,re.I)]
assert not warnings
assert 'PASS integrated_selector_backend_full_outputs_capture_guards_immutable_refund' in log and 'GU_PROFILE_RESTORED full_hidden_routed_outputs_descriptors_bitexact1' in log
raw=next(c.glob('*.att'));assert raw.stat().st_size<67108864
result={'scope':'actual production GPU kernel; synthetic compact IQ2 weights/activations/routes; filtered mechanism sample, not model throughput or global idle','execution':execution,'matching_dispatch_ids':[int(r['Dispatch_Id']) for r in matches],'selected_matching_ordinal':18,'selected_trace_row':selected,'code_object_sha256':sha(obj),'whole_object_identity_implies_text_and_note_identity':True,'raw_ATT_bytes':raw.stat().st_size,'buffer_capacity_bytes':67108864,'warnings':warnings,'real_complete_waves':real,'sentinel_complete_waves':len(sentinel),'incomplete_or_other_waves':other,'expected_WMMA_per_real_wave':5120,'total_real_WMMA':wmma,'instruction_entries':dict(mix),'instruction_entries_per_WMMA':{k:v/wmma for k,v in mix.items()},'largest_real_wave_wait_stall_fields_raw_units':[{'code_index':i,'PC':code[i][5],'instruction':code[i][0],'sum_instruction_stall_field':n} for i,n in pcs.most_common(15)],'metadata':{'logical_VGPR':253,'SGPR':46,'private_bytes':0,'spills':0,'LDS_bytes':55296,'wavefront':32,'WGP_mode':1},'caveats':['trace reports VGPR256/SGPR128; preserve separately from code-object counts','one decoded entry counts one even dual VALU','raw ATT instruction stall fields overlap among waves and are not wall/global idle','tick frequency not established: raw units are not nanoseconds','only selected CU1/SIMD0, four real complete waves; sentinels excluded from real-wave instruction census'],'input_hashes':{str(f.relative_to(d)):sha(f) for f in [d/'plan.json',d/'capture-driver.log',c/'current-gu-big_kernel_trace.csv',ui/'code.json',raw]}}
result['wait_frontier']={'wait_instruction_hits':dict(wait_hits),'wait_instruction_stall_field_sum':dict(wait_stalls),'SDK_producer_link_occurrences':dict(frontier),'caveat':'outstanding producer links are not independently attributed causal latency; sums overlap among waves'}
s=json.dumps(result,indent=2)+'\n'
if a.output:a.output.write_text(s)
else:print(s)
