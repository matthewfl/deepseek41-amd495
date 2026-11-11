#!/usr/bin/env python3
"""Read bounded prepared-IQ2 slices; inventory logical magnitude-table entries."""
import argparse,hashlib,json,pathlib,sys,os
import numpy as np
r=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'runtime/deps/llama.cpp/gguf-py'))
from gguf import GGUFReader,GGMLQuantizationType
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--model',required=True,type=pathlib.Path);ap.add_argument('--output',required=True,type=pathlib.Path);a=ap.parse_args();p=a.output.resolve();p.mkdir(exist_ok=False);model=a.model.resolve();before=model.stat();reader=GGUFReader(str(model),'r');tensors={t.name:t for t in reader.tensors};aggregate=np.zeros(1<<20,dtype=np.uint64);records=[];bytes_read=0

def describe(hist):
 ids=np.flatnonzero(hist);counts=hist[ids];order=np.argsort(counts)[::-1];weights=counts[order].astype(np.float64);cumulative=np.cumsum(weights);total=int(hist.sum());half=ids>>4;mantissa=half&1023;exponent=(half>>10)&31;compressed=(((exponent==0).astype(np.int64)*1024+mantissa)<<4)|(ids&15)
 return {'group_observations':total,'unique_half_patterns':int(np.unique(half).size),'unique_half_subscale_entries':len(ids),'logical_8byte_entry_payload':len(ids)*8,'logical_64byte_lines':int(np.unique(ids//8).size),'logical_128byte_lines':int(np.unique(ids//16).size),'normalized_mantissa_subscale_entries':int(np.unique(compressed).size),'normalized_logical_8byte_payload':int(np.unique(compressed).size)*8,'finite_nonzero_normal_group_observations':int(hist[ids[(exponent!=0)&(exponent!=31)]].sum()),'zero_or_subnormal_group_observations':int(hist[ids[exponent==0]].sum()),'nonfinite_group_observations':int(hist[ids[exponent==31]].sum()),'entry_counts_for_probability_mass':{str(f):int(np.searchsorted(cumulative,total*f)+1)for f in [.5,.9,.99,1.]},'caveat':'unique logical table addresses/payload, not physical cache hits, live working set or bandwidth; aggregates span different calls/layers'}
for layer in [0,4,8,16]:
 for role in ['gate','up']:
  t=tensors[f'blk.{layer}.ffn_{role}_exps.weight'];assert t.tensor_type==GGMLQuantizationType.IQ2_XXS and t.shape.tolist()==[5120,2304,384]
  hist=np.zeros(1<<20,dtype=np.uint64);slices=[]
  for expert in range(48,56):
   raw=np.array(t.data[expert],copy=True,dtype=np.uint8);blocks=raw.reshape(2304,20,66);half=blocks[:,:,0].astype(np.uint32)|(blocks[:,:,1].astype(np.uint32)<<8);nibbles=blocks[:,:,9::8]>>4;assert nibbles.shape==(2304,20,8)
   keys=(half[:,:,None]<<4)|nibbles.astype(np.uint32);h=np.bincount(keys.ravel(),minlength=1<<20).astype(np.uint64);hist+=h;bytes_read+=raw.nbytes
   slices.append({'expert':expert,'source_bytes':raw.nbytes,'sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'distribution':describe(h)})
   if layer==8: (p/(role+'-expert'+str(expert)+'-scales.u16')).write_bytes(half.astype('<u2').tobytes())
  aggregate+=hist;records.append({'layer':layer,'role':role,'tensor':t.name,'tensor_data_offset':int(t.data_offset),'distribution':describe(hist),'expert_slices':slices});print(layer,role,describe(hist)['unique_half_subscale_entries'],flush=True)
after=model.stat();assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
result={'scope':'read-only prepared checkpoint samples; eight experts48..55 at four full-prefix layers0/4/8/16, both G/U; not active adaptive version or wholemodel/runtime-weighted census','model':str(model),'model_stat':{'device':before.st_dev,'inode':before.st_ino,'size':before.st_size,'mtime_ns':before.st_mtime_ns},'sampled_payload_bytes':bytes_read,'records':records,'aggregate':describe(aggregate),'original_synthetic_fixture_domain':{'unique_half_patterns':72,'all_subscales_upper_bound_entries':72*16,'logical_entry_payload_upper_bound_bytes':72*16*8,'source':'compact-k32-paired-host-v2/fixture.cpp scale expression; range block+2*(row%13)+3*expert+7*role=0..71; code/subscale distribution not a replay claim'},'GPU_execution':False}
(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');np.save(p/'aggregate-entry-counts.npy',aggregate);print(json.dumps(result['aggregate'],indent=2))
