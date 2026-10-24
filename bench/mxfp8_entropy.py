import sys,json,numpy as np,math,hashlib
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/runtime/deps/llama.cpp/gguf-py')
from gguf import GGUFReader
p=json.load(open('/home/llm-server/.cache/ds41-runs/norm-mirror-source-screen.json'))['source']
r=GGUFReader(p);out=[];allhist=np.zeros(256,dtype=np.int64)
for t in r.tensors:
 if not any(t.name==f'blk.{layer}.{suffix}.weight' for layer in (0,20,39) for suffix in ('attn_kv','attn_q_a','attn_q_b','attn_output_a','attn_output_b','ffn_gate_shexp','ffn_down_shexp')):continue
 raw=t.data.reshape(-1).view(np.uint8);nblocks=len(raw)//264
 idx=np.linspace(0,nblocks-1,min(512,nblocks),dtype=np.int64)
 blocks=np.stack([raw[i*264:(i+1)*264] for i in idx]);v=blocks[:,8:].reshape(-1);h=np.bincount(v,minlength=256);allhist+=h
 prob=h[h>0]/len(v);entropy=float(-np.sum(prob*np.log2(prob)))
 mag=np.bincount(v&127,minlength=128);mp=mag[mag>0]/len(v)
 top=np.argsort(h)[-64:];pout=1-float(h[top].sum()/len(v))
 distinct=np.array([len(np.unique(x)) for x in blocks[:,8:].reshape(-1,32)])
 out.append(dict(name=t.name,shape=t.shape.tolist(),sample_blocks=len(idx),sample_bytes=blocks.size,sha256=hashlib.sha256(blocks.tobytes()).hexdigest(),entropy_bits=entropy,magnitude_entropy_bits=float(-sum(mp*np.log2(mp))),zero_fraction=float((h[0]+h[128])/len(v)),top64_coverage=1-pout,global64_bitmap_exception_bits=7+8*pout,local32_distinct_mean=float(distinct.mean()),local32_distinct_min=int(distinct.min()),local32_distinct_max=int(distinct.max())))
prob=allhist[allhist>0]/allhist.sum();result=dict(source=p,method='512 evenly spaced native264 blocks per selected tensor; scale8+payload256',tensors=out,total_sample_bytes=sum(x['sample_bytes'] for x in out),pooled_entropy_bits=float(-sum(prob*np.log2(prob))),histogram=allhist.tolist())
open('/home/llm-server/.cache/ds41-runs/mxfp8-lossless-screen/results.json','w').write(json.dumps(result,indent=2)+'\n')
for x in out:print(x['name'],round(x['entropy_bits'],3),round(x['top64_coverage'],3),round(x['global64_bitmap_exception_bits'],3),round(x['local32_distinct_mean'],1))
print('pooled',result['pooled_entropy_bits'],'bytes',result['total_sample_bytes'])
