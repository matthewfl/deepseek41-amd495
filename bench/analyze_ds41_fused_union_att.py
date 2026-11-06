#!/usr/bin/env python3
"""Offline ATT/trace evidence; sampled wave units never device wall fractions."""
import argparse,pathlib,csv,json,collections,statistics,hashlib,subprocess,re
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--frozen',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--fused-dispatch',type=int,default=8);a=p.parse_args();r=list(csv.DictReader((a.artifact/'matched_kernel_trace.csv').open()));out={'artifact':str(a.artifact),'scope':'selectedCU1SIMD0SE0,firstlowunionnumericdispatch;notdevicewallfractions','arms':{}}
for dp,tag in [(4,'QK'),(6,'PV'),(a.fused_dispatch,'fused')]:
 row=next(x for x in r if int(x['Dispatch_Id'])==dp);ui=next(a.artifact.glob(f'ui*dispatch_{dp}'));code=json.load(open(ui/'code.json'))['code'];hist=collections.Counter();entries=collections.Counter();events=[];bar=[];bad=[]
 for f in ui.glob('se*wv*.json'):
  d=json.load(open(f));w=d['wave'];ins=w['instructions'];ops=[code[x[4]][0] for x in ins];wm=sum('wmma' in x for x in ops);hist[wm]+=1;assert(w['cu'],w['simd'])==(1,0);bars=[x[3] for x,o in zip(ins,ops) if o.startswith('s_barrier')];bar+=bars
  if len(ins)!=d['num_insts']or len(ins)!=d['num_stitched']or ops[-1]!='s_endpgm':bad.append(f.name)
  assert wm==(128 if tag=='QK' else 160 if tag=='PV' else wm);assert tag!='fused'or(wm%16==0 and len(bars)==3*(wm//16))
  for op in ops:entries['WMMA' if 'wmma' in op else 'LDS' if op.startswith('ds_') else 'global_load' if op.startswith('global_load')else 'VALU' if op.startswith('v_')else 'barrier' if 'barrier' in op else 'wait' if op.startswith('s_wait')else 'control']+=1
  events.extend([(w['begin'],1),(w['end'],-1)])
 active=peak=0
 for t,v in sorted(events):active+=v;peak=max(peak,active)
 st=list(csv.DictReader(next(a.artifact.glob(f'stats*dispatch_{dp}.csv')).open()));total=sum(k*v for k,v in hist.items());assert total==sum(int(x['Hitcount']) for x in st if 'wmma' in x['Instruction'])
 out['arms'][tag]={'dispatch':row,'WMMA_wave_histogram':dict(hist),'integrity_problems':bad,'all_complete':not bad,'observed_max_SIMD_wave_concurrency':peak,'median_barrier_latency_units':statistics.median(bar),'dynamic_decoded_entries':dict(entries),'entries_per_observed_WMMA':{k:v/total for k,v in entries.items()},'top_stall_PCs':[{'PC':hex(int(x['Vaddr'])),'instruction':x['Instruction'],'hits':int(x['Hitcount']),'stall_units':int(x['Stall']),'stall_per_hit':int(x['Stall'])/int(x['Hitcount'])}for x in sorted(st,key=lambda x:int(x['Stall']),reverse=True)[:16]]}
log=(a.artifact/'driver.log').read_text();n=5+sum(map(int,re.findall(r'WINDOW\d candidate reps(\d+)',log.split('RESULT ')[0])));out['trace_case_split_low_candidate_calls']=n
for role,key in [('qsa_union_build','builder'),('ds41_fused_union_probe','consumer')]:
 rows=[x for x in r if role in x['Kernel_Name']];
 if not rows:out[key+'_trace_durations_ms']=None;continue
 out[key+'_trace_durations_ms']={'low_median_excludingfirst':statistics.median((int(x['End_Timestamp'])-int(x['Start_Timestamp']))/1e6 for x in rows[1:n]),'high_median_excludingfirst':statistics.median((int(x['End_Timestamp'])-int(x['Start_Timestamp']))/1e6 for x in rows[n+1:]),'low_calls':n,'total_calls':len(rows)}
for name,path in [('frozen',a.frozen),('captured',a.artifact/'matched_gfx1151_code_object_id_2.out')]:
 dest=a.artifact/(name+'.text');subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section',f'.text={dest}',str(path)],check=True);out[name+'_text_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
assert out['frozen_text_sha256']==out['captured_text_sha256'];out['trace_csv_sha256']=hashlib.sha256((a.artifact/'matched_kernel_trace.csv').read_bytes()).hexdigest();a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output)
