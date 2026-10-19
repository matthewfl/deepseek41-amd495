"""Released tensor bytes and disk Engram output vs original shard reads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint,DiskEngramEmbedding

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',required=True);a=p.parse_args()
checkpoint=NativeCheckpoint(a.catalog,chunk_bytes=1<<20)
root=Path(checkpoint.metadata['source_root'])
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
headers={}
def original(name,offset=0,size=None):
 shard=index[name]
 with (root/shard).open('rb') as file:
  if shard not in headers:
   length=int.from_bytes(file.read(8),'little');headers[shard]=(length,json.loads(file.read(length)))
  length,header=headers[shard]
  start,end=header[name]['data_offsets'];size=end-start-offset if size is None else size
  file.seek(8+length+start+offset);payload=file.read(size)
  assert len(payload)==size
  return payload
name='layers.0.attn.wq_a.weight'
dense=checkpoint.tensor(name,device='cuda',max_bytes=8<<20)
dense_hash=hashlib.sha256(bytes(dense.view(torch.uint8).cpu().flatten().tolist())).hexdigest()
assert dense_hash==hashlib.sha256(original(name)).hexdigest()
dense_bytes=checkpoint.stats()['payload_bytes'];dense_reads=checkpoint.stats()['read_calls']
prefix='layers.1.engram.embed'
module=DiskEngramEmbedding(checkpoint,prefix,workers=4)
last=module.num_embeddings-1
ids=[[0,123456,100000003,123456,-1],[last,1,0,last+1,-2]]
indices=torch.tensor(ids,dtype=torch.int64,device='cuda')
actual=module(indices).cpu()
reference=[]
for row in ids:
 expected=[]
 for index_value in row:
  if not 0<=index_value<module.num_embeddings:
   expected.append([0.]*module.dim);continue
  values=torch.frombuffer(bytearray(original(prefix+'.weight',index_value*module.dim,module.dim)),dtype=torch.float8_e4m3fn).float().tolist()
  scale=original(prefix+'.scale',index_value*(module.dim//32),module.dim//32)
  assert 255 not in scale
  expected.append([v*math.ldexp(1.,scale[i//32]-127) for i,v in enumerate(values)])
 reference.append(expected)
reference=torch.tensor(reference,dtype=torch.bfloat16)
assert torch.isfinite(actual.float()).all()
assert torch.equal(actual.view(torch.int16),reference.view(torch.int16))
assert module.rows_read==5
assert checkpoint.stats()['payload_bytes']-dense_bytes==5*264
assert sum(param.numel() for param in module.parameters())==0
module.close();checkpoint.close()
print(json.dumps({'status':'PASS','source_identity':checkpoint.metadata['source_identity'],'dense_tensor':name,'dense_bytes_exact':dense_bytes,'dense_native_sha256':dense_hash,'dense_bounded_reads':dense_reads,'engram_table_rows':module.num_embeddings,'engram_table_native_bytes':module.num_embeddings*(module.dim+module.dim//32),'engram_unique_rows_read':module.rows_read,'engram_payload_bytes':1320,'engram_output_bf16_values_exact':actual.numel(),'engram_resident_table_parameters':0,'scope':'Real native dense upload and sampled NVMe Engram rows vs independent original safetensors header/payload reads; no full-model/TPS or cold-NVMe bandwidth claim'},indent=2))
