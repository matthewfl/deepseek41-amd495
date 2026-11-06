#!/usr/bin/env python3
"""Offline complete-wave native ATT audit; decoder work is not wall utilization."""
import collections,csv,hashlib,json,pathlib,subprocess
base=pathlib.Path.home()/'.cache/ds41-runs/native-packet-current1024-att'; cap=base/'capture';ui=cap/'ui_output_agent_36784_dispatch_83'
code=json.loads((ui/'code.json').read_text())['code'];entry=code[0][5];obj=code[0][4];hist=collections.Counter();pcs=collections.defaultdict(lambda:[0,0,0]);cats=collections.Counter();events=[];allhits=0
for f in ui.glob('se*wv*.json'):
 d=json.loads(f.read_text());w=d['wave'];ins=w['instructions'];assert len(ins)==d['num_insts']==d['num_stitched'];ops=[code[x[4]][0] for x in ins];assert ops[-1]=='s_endpgm';assert all(code[x[4]][4]==obj for x in ins);assert code[ins[0][4]][5]==entry
 n=sum('v_wmma' in x for x in ops);hist[n]+=1;allhits+=len(ins)
 if n!=2560:assert n==0;continue
 events.extend([(w['begin'],1),(w['end'],-1)])
 for x,op in zip(ins,ops):
  z=pcs[x[4]];z[0]+=1;z[1]+=x[2];z[2]+=x[3]
  k='WMMA' if 'v_wmma' in op else 'wait' if op.startswith('s_wait') else 'barrier' if 'barrier' in op else 'LDS_load' if op.startswith('ds_load') else 'LDS_store' if op.startswith('ds_store') else 'VMEM_load' if op.startswith(('global_load','flat_load','buffer_load','s_buffer_load')) else 'other_VALU' if op.startswith('v_') else 'SALU_control_other';cats[k]+=1
stats=list(csv.DictReader(next(cap.glob('stats*.csv')).open()));assert sum(int(x['Hitcount']) for x in stats)==allhits
trace=list(csv.DictReader(next(cap.glob('*kernel_trace.csv')).open()));r=next(x for x in trace if int(x['Dispatch_Id'])==83);assert 'ds41_bulk_native_gate_up<128, 32, 32>' in r['Kernel_Name'];ordinal=sum('ds41_bulk_native_gate_up<128, 32, 32>' in x['Kernel_Name'] for x in trace if int(x['Dispatch_Id'])<=83);assert ordinal==5
wm=hist[2560]*2560;rows=[{'pc':hex(code[i][5]),'instruction':code[i][0],'hits':v[0],'stall':v[1],'latency':v[2],'stall_per_hit':v[1]/v[0]} for i,v in pcs.items()];live=peak=0
for _,delta in sorted(events,key=lambda z:(z[0],z[1])):live+=delta;peak=max(peak,live)
co=cap/'native1024_gfx1151_code_object_id_2.out';text=base/'captured.text';subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.text='+str(text),str(co)],check=True)
dso=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime/libggml-hip.so.0');offset=dso.read_bytes().find(text.read_bytes());assert offset>=0
out={'scope':'CU1/SIMD0 sampled complete real waves only. Decoder stall/latency are NOT additive wall fractions or device utilization. Synthetic input/routes and original expert0 six FP4 payloads; not authenticated selected versions.','dispatch':r,'matching_ordinal':ordinal,'wave_histogram':dict(hist),'full_wave_WMMA':wm,'instruction_hits':dict(cats),'hits_per_WMMA':{k:v/wm for k,v in cats.items()},'peak_observed_real_wave_overlap':peak,'top_stall_full_waves':sorted(rows,key=lambda x:x['stall'],reverse=True)[:24],'integrity':{'stitched_entry_end_codeobject':True,'CSV_all_wave_hit_sum_agrees':True,'captured_codeobject_sha256':hashlib.sha256(co.read_bytes()).hexdigest(),'captured_text_sha256':hashlib.sha256(text.read_bytes()).hexdigest(),'full_text_exactly_embedded_in_frozen_DSO_at_offset':offset,'frozen_DSO':str(dso),'frozen_DSO_sha256':hashlib.sha256(dso.read_bytes()).hexdigest()}}
(base/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:out[k] for k in ('wave_histogram','instruction_hits','hits_per_WMMA','peak_observed_real_wave_overlap','integrity')},indent=2))
