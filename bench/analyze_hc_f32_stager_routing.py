#!/usr/bin/env python3
"""Offline first-boundary routing/quantization diagnosis; no GPU."""
import argparse,pathlib,json,hashlib,numpy as np
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);a=p.parse_args();root=a.artifact;d=root/'causal'
def raw(arm,name,dtype):return np.memmap(d/f'arm{arm}-routing-{name}.bin',dtype=dtype,mode='r')
def met(x,y):
 x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64);e=y-x;ss=float(np.sum(x*x));return dict(elements=x.size,different=int(np.count_nonzero(e)),nmse=float(np.sum(e*e))/ss if ss else 0,maxabs=float(np.max(abs(e))),refmax=float(np.max(abs(x))))
def bf(x):return (np.asarray(x,dtype=np.uint32)<<16).view(np.float32)
r={'scope':'first member/first layer; same older HC bank; unchanged failure gates','metadata':{}}
for name in ['ids','weights','journal','formats','ids_src','ids_dst','bounds','desc_big','desc_small']:
 x=raw(0,name,np.uint8);y=raw(1,name,np.uint8);r['metadata'][name]={'bytes':x.size,'different_bytes':int(np.count_nonzero(x!=y))}
ids=[raw(i,'ids',np.int32).reshape(-1,6)for i in [0,1]];w=[raw(i,'weights',np.float32).reshape(-1,6)for i in [0,1]];fmt=raw(0,'formats',np.uint8);r['formats']=fmt.tolist();r['routing']={'changed_slot_ids':int(np.count_nonzero(ids[0]!=ids[1])),'changed_expert_sets':sum(not np.array_equal(np.sort(x),np.sort(y))for x,y in zip(*ids)),'weights_slotwise':met(w[0],w[1])}
# Compare route weights by expert identity, not arbitrary ranking slot.
order=[np.argsort(x,axis=1)for x in ids];r['routing']['weights_expert_aligned']=met(np.take_along_axis(w[0],order[0],axis=1),np.take_along_axis(w[1],order[1],axis=1))
r['compaction_pair_sets_equal']=[]
bounds=raw(0,'bounds',np.int32)
for e in range(len(fmt)):
 pairs=[]
 for arm in [0,1]:
  src=raw(arm,'ids_src',np.int32)[bounds[e]:bounds[e+1]];dst=raw(arm,'ids_dst',np.int32)[bounds[e]:bounds[e+1]];pairs.append(np.sort((src.astype(np.int64)<<32)|dst.astype(np.uint32)))
 r['compaction_pair_sets_equal'].append(bool(np.array_equal(*pairs)))
r['activation']={};changed_masks={}

for name in ['compact_input_bf16','native_input_fp8rounded_bf16']:
 x=raw(0,name,np.uint16).reshape(-1,5120)[:len(ids[0])];y=raw(1,name,np.uint16).reshape(-1,5120)[:len(ids[1])];r['activation'][name]=met(bf(x),bf(y));r['activation'][name]['tokens_changed']=int(np.count_nonzero(np.any(x!=y,axis=1)));r['activation'][name]['word_change_fraction']=float(np.mean(x!=y));key=lambda z:np.where((z&32768)!=0,(~z)&65535,z|32768).astype(np.int32);r['activation'][name]['max_ordered_bf16_ulp_distance']=int(abs(key(x)-key(y)).max());r['activation'][name]['max_nonzero_same_sign_ulp_distance']=int(np.max(abs(x.astype(np.int32)-y.astype(np.int32))[((x^y)&32768)==0]));r['activation'][name]['max_ordered_ulp_abs_at_least_0_001']=int(np.max(abs(key(x)-key(y))[(abs(bf(x))>=1e-3)&(abs(bf(y))>=1e-3)]));changed_masks[name]=np.any(x!=y,axis=1)
# Hidden is original route-slot ordered, so align by expert per token before comparison.
h=[raw(i,'hidden_bf16',np.uint16).reshape(-1,6,2304)[:len(ids[i])]for i in [0,1]];h=[np.take_along_axis(h[i],order[i][:,:,None],axis=1)for i in [0,1]];experts=np.take_along_axis(ids[0],order[0],axis=1);r['hidden']={}
for label,mask in [('compact',fmt[experts]==16),('native',fmt[experts]==4)]:r['hidden'][label]=met(bf(h[0][mask]),bf(h[1][mask]))
xx=np.memmap(d/'arm0-finish-ffn_output.f32',dtype=np.float32,mode='r').reshape(-1,5120);yy=np.memmap(d/'arm1-finish-ffn_output.f32',dtype=np.float32,mode='r').reshape(-1,5120);energy=np.sum((yy.astype(np.float64)-xx)**2,axis=1);r['output_error_energy']={name:dict(tokens=int(mask.sum()),fraction=float(energy[mask].sum()/energy.sum()))for name,mask in changed_masks.items()};r['output_error_energy']['no_input_word_change_fraction']=float(energy[~np.logical_or.reduce(list(changed_masks.values()))].sum()/energy.sum())
r['input_hashes']={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(d.glob('*routing*'))}
(root/'routing-analysis.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items()if k!='input_hashes'},indent=2))
