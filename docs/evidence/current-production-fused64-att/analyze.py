#!/usr/bin/env python3
import pathlib,json,csv,collections,statistics,hashlib,shutil
r=pathlib.Path('/home/llm-server/.cache/ds41-runs/current-production-fused64-att');out=pathlib.Path(__file__).resolve().parent
ui=next(r.glob('ui*dispatch_15'));code=json.loads((ui/'code.json').read_text())['code'];hist=collections.Counter();count=collections.Counter();events=[];bars=[];bad=[];wavefiles=list(ui.glob('se*wv*.json'))
def cat(op):
 if 'wmma' in op:return 'WMMA'
 if op.startswith('ds_load'):return 'LDS_load'
 if op.startswith('ds_store'):return 'LDS_store'
 if op.startswith('global_load'):return 'global_load'
 if op.startswith('global_store'):return 'global_store'
 if op.startswith('s_wait'):return 'wait'
 if 'barrier' in op:return 'barrier'
 if op.startswith('v_'):return 'other_VALU'
 return 'control_other'
for f in wavefiles:
 d=json.loads(f.read_text());w=d['wave'];ins=w['instructions'];assert (w['cu'],w['simd'])==(1,0);assert all(0<=x[4]<len(code)for x in ins);ops=[code[x[4]][0].strip()for x in ins];wm=sum('wmma' in x for x in ops);hist[wm]+=1
 if len(ins)!=d['num_insts']or len(ins)!=d['num_stitched']or ops[-1]!='s_endpgm'or code[ins[0][4]][5]!=code[1][5]or any(code[x[4]][4]!=2 for x in ins):bad.append(f.name)
 for op in ops:count[cat(op)]+=1
 bars.extend(x[3]for x,o in zip(ins,ops)if o.startswith('s_barrier'));events.extend([(w['begin'],1),(w['end'],-1)])
assert not bad and set(hist)=={640};total=count['WMMA'];st=list(csv.DictReader(next(r.glob('stats*dispatch_15.csv')).open()));assert total==sum(int(x['Hitcount'])for x in st if 'wmma' in x['Instruction']);active=peak=0
for t,x in sorted(events):active+=x;peak=max(peak,active)
trace=list(csv.DictReader((r/'fused64_kernel_trace.csv').open()));dispatch=next(x for x in trace if x['Dispatch_Id']=='15');assert dispatch==next(x for x in trace if x['Kernel_Name'].startswith('ds41_prefill_fused64::kernel('))
assert hashlib.sha256((r/'captured.text').read_bytes()).digest()==hashlib.sha256((r/'qualified_private.text').read_bytes()).digest()
result={'scope':'CU1/SIMD0/SE0, first actual integrated consumer dispatch; sampled units NOT wall fractions','dispatch':dispatch,'logical_resources':{'VGPR':188,'SGPR':28,'LDS':57632,'private':0,'spills':0},'complete_waves':len(wavefiles),'wave_WMMA_histogram':dict(hist),'integrity_failures':bad,'observed_peak_SIMD_waves':peak,'median_barrier_latency_units':statistics.median(bars),'dynamic_instruction_entries':dict(count),'entries_per_WMMA':{k:v/total for k,v in count.items()},'top_stall_PCs':[{'PC':hex(int(x['Vaddr'])),'instruction':x['Instruction'],'hits':int(x['Hitcount']),'stall_units':int(x['Stall']),'stall_per_hit':int(x['Stall'])/int(x['Hitcount'])}for x in sorted(st,key=lambda x:int(x['Stall']),reverse=True)[:25]],'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in [r/'captured.text',r/'qualified_private.text',r/'fused64_kernel_trace.csv',r/'fused64_gfx1151_code_object_id_2.out']}}
log=(r/'driver.log').read_text();assert 'PASS optin fused64' in log and 'fallbacks=0' in log;result['oracle_normal0']=json.loads((r/'result.json').read_text())['returncode']==0
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
for p in [r/'plan.json',r/'driver.log',r/'result.json',next(r.glob('stats*dispatch_15.csv'))]:shutil.copyfile(p,out/p.name)
print(json.dumps({k:result[k]for k in ['complete_waves','wave_WMMA_histogram','observed_peak_SIMD_waves','dynamic_instruction_entries','entries_per_WMMA']},indent=2))
