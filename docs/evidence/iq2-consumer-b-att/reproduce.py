import pathlib,json,collections,hashlib,subprocess,csv
r=pathlib.Path.home()/'.cache/ds41-runs/iq2-consumer-b-att';o=pathlib.Path('/home/llm-server/ds41-route-hist/docs/evidence/iq2-consumer-b-att');o.mkdir(exist_ok=True,parents=True);result={'scope':'SE0/CU1/SIMD0 complete observed waves, overlapping ATT timeline units notwallfractions','arms':{}}
for dis in [22,23]:
 ui=next(r.glob(f'ui*dispatch_{dis}'));code=json.loads((ui/'code.json').read_text())['code'];roles=collections.Counter();cats=collections.defaultdict(collections.Counter);pcs=collections.defaultdict(lambda:[0,0]);
 for p in ui.glob('se*wv*.json'):
  d=json.loads(p.read_text());ins=d['wave']['instructions'];ops=[code[i[4]] for i in ins];assert len(ins)==d['num_insts']==d['num_stitched'] and ops[-1][0]=='s_endpgm';n=sum('wmma' in c[0] for c in ops);assert n in ([5120] if dis==22 else [0,5120]);role='consumer' if n else 'producer';roles[role]+=1
  for i,c in zip(ins,ops):
   pc=c[5];cl='GUready_poll' if dis==23 and 0x2bc0<=pc<0x2e40 else 'Barrived_poll' if dis==23 and 0x2964<=pc<0x2bb8 else 'Bretired_poll' if dis==23 and 0x2694<=pc<0x2904 else 'B_VMEM_write_completion' if dis==23 and pc==0x2904 else 'consumer_LDS_WMMA' if dis==23 and 0x2e80<=pc<0x3140 else 'other';z=cats[role+':'+cl];z['entries']+=1;z['stall']+=i[2];z['latency']+=i[3];v=pcs[(hex(pc),c[0])];v[0]+=1;v[1]+=i[2]
 result['arms'][str(dis)]={'complete_waves':dict(roles),'WMMA':roles['consumer']*5120,'regions':{k:dict(v) for k,v in cats.items()},'top_PCs':[{'pc':p,'op':op,'hits':v[0],'stall':v[1]} for (p,op),v in sorted(pcs.items(),key=lambda x:x[1][1],reverse=True)[:20]],'raw_bytes':next(r.glob(f'*_0_{dis}.att')).stat().st_size}
hashes={}
for p in [r.parent/'iq2-consumer-b-math/baseline.hsaco',r.parent/'iq2-consumer-b-math/kernel.hsaco',*r.glob('*code_object_id*.out')]:
 dst=r/(p.name+'.text');subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.text='+str(dst),str(p)],check=True);hashes[str(p)]=hashlib.sha256(dst.read_bytes()).hexdigest()
assert hashes[str(r.parent/'iq2-consumer-b-math/baseline.hsaco')]==hashes[str(r/'paired_gfx1151_code_object_id_1.out')];assert hashes[str(r.parent/'iq2-consumer-b-math/kernel.hsaco')]==hashes[str(r/'paired_gfx1151_code_object_id_2.out')];result['text_hashes']=hashes;(o/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
