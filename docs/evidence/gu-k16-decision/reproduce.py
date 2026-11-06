import pathlib,json,csv,collections,hashlib,subprocess
r=pathlib.Path.home()/'.cache/ds41-runs/gu-k16-delivery-att';result={'scope':'CU1/SIMD0 complete-wave overlapping ATT timeline units; not wall fractions','arms':{}}
for dis in [8,9]:
 ui=next(r.glob(f'ui*dispatch_{dis}'));code=json.loads((ui/'code.json').read_text())['code'];cat=collections.Counter();stall=collections.Counter();latency=collections.Counter();top=collections.defaultdict(lambda:[0,0,0]);nwave=0
 for p in ui.glob('se*wv*.json'):
  d=json.loads(p.read_text());ins=d['wave']['instructions'];ops=[code[i[4]] for i in ins];assert len(ins)==d['num_insts']==d['num_stitched'] and ops[-1][0]=='s_endpgm';assert sum('wmma' in c[0] for c in ops)==5120;nwave+=1
  for i,c in zip(ins,ops):
   op=c[0];kind='WMMA' if 'wmma' in op else 'wait' if op.startswith('s_wait') else 'barrier' if op.startswith('s_barrier') else 'LDSload' if op.startswith('ds_load') else 'VMEMload' if op.startswith(('global_load','flat_load','buffer_load')) else 'otherVALU' if op.startswith('v_') else 'SALU_control';cat[kind]+=1;stall[kind]+=i[2];latency[kind]+=i[3];z=top[(hex(c[5]),op)];z[0]+=1;z[1]+=i[2];z[2]+=i[3]
 result['arms'][str(dis)]={'complete_waves':nwave,'counts':dict(cat),'counts_per_WMMA':{k:v/cat['WMMA'] for k,v in cat.items()},'stall_per_WMMA':{k:v/cat['WMMA'] for k,v in stall.items()},'latency_per_WMMA':{k:v/cat['WMMA'] for k,v in latency.items()},'top_stalls':[{'pc':p,'op':op,'hits':v[0],'stall':v[1],'latency':v[2]} for (p,op),v in sorted(top.items(),key=lambda z:z[1][1],reverse=True)[:16]]}
for key,p in [('frozen',r.parent/'gu-k16-sustained/gu-ablation.0.hipv4-amdgcn-amd-amdhsa--gfx1151'),('captured',r/'delivery_gfx1151_code_object_id_2.out')]:
 dest=r/(key+'.text');subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.text='+str(dest),str(p)],check=True);result[key+'_text_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
assert result['frozen_text_sha256']==result['captured_text_sha256']
full=big=small=routes=0;hashes={}
for p in pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1/route-histograms').glob('*.json'):
 d=json.loads(p.read_text());hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 for n,f in zip(d['expert_counts'],d['formats']):
  if f!=16:continue
  routes+=n
  if n>=65:big+=(n+127)//128;full+=n//128
  else:small+=bool(n)
result['actual85_hist_compact']={'files':len(hashes),'routes':routes,'big128_tiles':big,'full128_tiles':full,'full_fraction_of_big_tiles':full/big,'small64_tiles':small,'input_hashes':hashes};print(json.dumps({k:v for k,v in result['actual85_hist_compact'].items() if k!='input_hashes'}));pathlib.Path('/home/llm-server/ds41-route-hist/docs/evidence/gu-k16-decision/receipt.json').write_text(json.dumps(result,indent=2)+'\n')
