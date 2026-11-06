import pathlib,json,collections,hashlib,subprocess,csv
r=pathlib.Path.home()/'.cache/ds41-runs/iq2-async-local-att'; out=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/docs/evidence/iq2-gu-local-fence/att/receipt.json');result={'scope':'SE0/CU1/SIMD0 complete observed waves only; overlapping ATT timeline units, not additive device-wall cycles','arms':{}}
for dis,name in [(22,'baseline'),(23,'candidate')]:
 ui=next(r.glob(f'ui_output*dispatch_{dis}'));code=json.loads((ui/'code.json').read_text())['code'];roles=collections.Counter();pc=collections.defaultdict(lambda:[0,0,0]);bad=[]
 for p in sorted(ui.glob('se*wv*.json')):
  d=json.loads(p.read_text());ins=d['wave']['instructions'];ops=[code[i[4]] for i in ins];n=sum('wmma' in c[0] for c in ops);ok=len(ins)==d['num_insts']==d['num_stitched'] and ops[-1][0]=='s_endpgm';assert ok;assert n in ([5120] if dis==22 else [0,5120]);assert (d['wave']['cu'],d['wave']['simd'])==(1,0);roles['consumer' if n else 'producer']+=1
  for i,c in zip(ins,ops):
   z=pc[(hex(c[5]),c[0])];z[0]+=1;z[1]+=i[2];z[2]+=i[3]
 stats=list(csv.DictReader(next(r.glob(f'stats*dispatch_{dis}.csv')).open()));assert sum(int(x['Hitcount']) for x in stats if 'wmma' in x['Instruction'])==roles['consumer']*5120
 result['arms'][name]={'dispatch':dis,'complete_waves':dict(roles),'WMMA':roles['consumer']*5120,'raw_bytes':next(r.glob(f'*_0_{dis}.att')).stat().st_size,'top_stall_PCs':[{'pc':p,'instruction':op,'hits':v[0],'stall':v[1],'latency':v[2]} for (p,op),v in sorted(pc.items(),key=lambda x:x[1][1],reverse=True)[:20]],'handoff_PCs':[{'pc':p,'instruction':op,'hits':v[0],'stall':v[1]} for (p,op),v in pc.items() if p in ['0x91a0c','0x91a10','0x91a20','0x948e4','0x948e8','0x912f8']]}
for name, original in [('baseline','baseline.hsaco'),('candidate','kernel.hsaco')]:
 frozen=r.parent/'iq2-async-module-local'/original
 hashes={}
 for label, obj in [('frozen',frozen)]+[(f'captured{i}',q) for i,q in enumerate(sorted(r.glob('paired_gfx1151_code_object_id_*.out')))]:
  dest=r/(name+'-'+label+'.text')
  subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.text='+str(dest),str(obj)],check=True)
  hashes[label]=hashlib.sha256(dest.read_bytes()).hexdigest()
 assert hashes['frozen'] in [v for k,v in hashes.items() if k!='frozen']
 result['arms'][name]['text_hashes']=hashes
result['artifacts']=str(r)
out.write_text(json.dumps(result,indent=2)+'\n');print(out)
