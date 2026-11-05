#!/usr/bin/env python3
"""Offline matched GU ATT: full5120-WMMA waves only; decoder units, not walltime."""
import collections,csv,hashlib,json,pathlib,subprocess
root=pathlib.Path.home()/'.cache/ds41-runs';arms={'original':root/'actual-iq2-bf16table-aosoa-att/original','aosoa':root/'actual-iq2-bf16table-aosoa-att/aosoa','raw':root/'actual-iq2-raw-packets-att/aosoa'};result={}
for arm,d in arms.items():
 ui=next(d.glob('ui_output*'));code=json.loads((ui/'code.json').read_text())['code'];hist=collections.Counter();all_hits=0;full=collections.defaultdict(lambda:[0,0,0]);problems=[]
 for f in ui.glob('se*_sm*_sl*_wv*.json'):
  j=json.loads(f.read_text());w=j['wave'];ins=w['instructions'];assert len(ins)==j['num_insts']==j['num_stitched'];assert code[ins[-1][4]][0]=='s_endpgm';assert all(0<=x[4]<len(code) and w['begin']<=x[0] and x[0]+x[3]<=w['end'] for x in ins)
  all_hits+=len(ins)
  n=sum('v_wmma' in code[x[4]][0]for x in ins);hist[n]+=1
  if n!=5120:continue
  for x in ins:
   z=full[x[4]];z[0]+=1;z[1]+=x[2];z[2]+=x[3]
 wm=hist[5120]*5120;categories=collections.defaultdict(lambda:[0,0,0]);pcs=[]
 for idx,vals in full.items():
  op=code[idx][0];cat='other'
  if op.startswith('s_waitcnt'):cat='VMEM_bearing_wait'if'vmcnt'in op else'LDS_only_wait'
  elif op.startswith('v_wmma'):cat='WMMA'
  elif op.startswith('s_barrier'):cat='barrier'
  elif op.startswith('v_'):cat='other_VALU'
  for i,v in enumerate(vals):categories[cat][i]+=v
  pcs.append({'pc':hex(code[idx][5]),'instruction':op,'hits':vals[0],'stall':vals[1],'latency':vals[2],'stall_per_hit':vals[1]/vals[0],'latency_per_hit':vals[2]/vals[0],'stall_per_observed_WMMA':vals[1]/wm})
 stats=list(csv.DictReader(next(d.glob('stats*.csv')).open()));assert sum(int(r['Hitcount']) for r in stats)==all_hits;assert sum(int(r['Hitcount'])for r in stats if 'v_wmma' in r['Instruction'])==sum(int(k)*v for k,v in hist.items())
 trace=list(csv.DictReader(next(d.glob('*kernel_trace.csv')).open()));sel=next(r for r in trace if int(r['Dispatch_Id'])==189);pattern='mmb_routed_glu_kernel<128, 128, 32, 64, 48, true>'if arm=='original'else'nibble_gu(';ordinal=sum(pattern in r['Kernel_Name']for r in trace if int(r['Dispatch_Id'])<=189);assert ordinal==(4 if arm=='original'else 3) and pattern in sel['Kernel_Name']
 frozen=root/('actual-iq2-bf16table-raw-packets-source/gfx1151.hsaco'if arm=='raw'else'actual-iq2-bf16table-aosoa-att/kernels.hsaco');capt=next(d.glob('*code_object_id_1.out'));ident={}
 for sec in ('text','note'):
  files=[]
  for label,path in [('captured',capt),('frozen',frozen)]:
   target=d/('raw-audit-'+label+'.'+sec);subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.'+sec+'='+str(target),str(path)],check=True,capture_output=True);files.append(target.read_bytes())
  ident[sec]=files[0]==files[1];assert ident[sec]
 result[arm]={'dispatch':189,'matching_ordinal':ordinal,'wave_histogram':dict(hist),'full_waves':hist[5120],'full_wave_WMMA':wm,'captured_code_identity':ident,'raw_ATT_bytes':next(d.glob('*.att')).stat().st_size,'all_instruction_hits':all_hits,'CSV_wave_counts_agree':True,'full_wave_VMEM_wait_sites':[r for r in pcs if 'vmcnt' in r['instruction']],'full_wave_barrier_sites':[r for r in pcs if r['instruction']=='s_barrier'],'categories':{k:{'hits':v[0],'stall':v[1],'latency':v[2],'stall_per_observed_WMMA':v[1]/wm,'latency_per_observed_WMMA':v[2]/wm}for k,v in categories.items()},'top_stall':sorted(pcs,key=lambda r:r['stall'],reverse=True)[:20],'top_latency':sorted(pcs,key=lambda r:r['latency'],reverse=True)[:12]}
print(json.dumps({'scope':'Only complete5120-WMMA sampled waves; decoder stall/latency statistics are NOT GPUglobalidle/walltime fractions. Unequal sample populations and locality remain. Mixed wait instructions do not isolate VMEM versusLDS.','arms':result},indent=2))
