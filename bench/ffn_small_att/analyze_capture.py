#!/usr/bin/env python3
"""CPU-only complete-wave census; a cutoff trace is never labeled complete."""
import argparse,collections,csv,hashlib,json,pathlib
p=argparse.ArgumentParser();p.add_argument('capture',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();u=next(a.capture.glob('ui_output*'));code=json.loads((u/'code.json').read_text())['code'];counts=collections.Counter();hist=collections.Counter();pcs=collections.defaultdict(lambda:[0,0,0]);groups=collections.defaultdict(lambda:[0,0,0]);waves=[]
def category(s):
 if 'wmma'in s:return 'WMMA'
 if s.startswith('s_waitcnt'):return 'WAIT_'+('VMEM_LDS'if 'vmcnt'in s and 'lgkmcnt'in s else 'VMEM'if 'vmcnt'in s else 'LDS_scalar')
 if 'barrier'in s:return 'barrier'
 if s.startswith(('flat_load','global_load','buffer_load','s_buffer_load')):return 'VMEM_load'
 if s.startswith('ds_read')or s.startswith('ds_load'):return 'LDS_load'
 if s.startswith('ds_write')or s.startswith('ds_store'):return 'LDS_store'
 if s.startswith('v_'):return 'otherVALU'
 return 'SALU_control_other'
for f in sorted(u.glob('se*.json')):
 d=json.loads(f.read_text());w=d['wave'];ins=w['instructions'];known=all(0<=i[4]<len(code)for i in ins);entry=bool(ins)and ins[0][4]==1;end=bool(ins)and known and code[ins[-1][4]][0].startswith('s_endpgm');stitched=d['num_insts']==d['num_stitched']==len(ins);complete=entry and end and known and stitched;wmma=sum('wmma'in code[i[4]][0]for i in ins if 0<=i[4]<len(code));status='complete_math'if complete and wmma else 'complete_no_WMMA'if complete else 'incomplete';counts[status]+=1;hist[f'{status}:{wmma}']+=1
 waves.append({'file':f.name,'status':status,'WMMA':wmma,'entry':entry,'endpgm':end,'stitched':stitched,'begin':w['begin'],'end':w['end'],'instructions':len(ins),'simd':w['simd'],'cu':w['cu']})
 if status!='complete_math':continue
 for i in ins:
  c=code[i[4]];key=(c[4],c[5],c[0]);pcs[key][0]+=1;pcs[key][1]+=i[2];pcs[key][2]+=i[3];g=groups[category(c[0])];g[0]+=1;g[1]+=i[2];g[2]+=i[3]
rows=[{'codeobj':k[0],'pc':hex(k[1]),'instruction':k[2],'count':v[0],'stall_raw':v[1],'latency_raw':v[2]}for k,v in pcs.items()];rows.sort(key=lambda x:x['stall_raw'],reverse=True)
trace=list(csv.DictReader(open(next(a.capture.glob('*kernel_trace.csv')))));targets=[r for r in trace if 'mmb_routed_glu_kernel<64, 64, 16, 32, 48, true>'in r['Kernel_Name']];raw=next(a.capture.glob('*.att'));result={'capture_complete':False,'reason':'tool explicitly reports cutoff before all waves ended','raw_bytes':raw.stat().st_size,'capacity':67108864,'target_dispatches':targets,'observed_counts':dict(counts),'wmma_histogram':dict(hist),'complete_math_instruction_categories':dict(groups),'top_complete_math_stall_PCs':rows[:40],'waves':waves,'scope':'complete selected-function waves from captured prefix only; not whole dispatch/global scheduler/idle; raw tick units only'};a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ['waves','target_dispatches']},indent=2))
