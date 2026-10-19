"""Original released Engram module with native dense weights and disk rows."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import ds41_official_kernels
from ds41_checkpoint import NativeCheckpoint,DiskEngramEmbedding

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',required=True);a=p.parse_args()
checkpoint=NativeCheckpoint(a.catalog)
root=Path(checkpoint.metadata['source_root'])
sys.path.insert(0,str(root/'inference'));sys.modules['kernel']=ds41_official_kernels
spec=importlib.util.spec_from_file_location('ds41_official_engram',root/'inference/model.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
config=json.loads((root/'config.json').read_text())['text_config']
args=SimpleNamespace(dim=5120,hc_mult=4,norm_eps=config.get('rms_norm_eps',1e-6))
prefix='layers.1.engram'
rows=checkpoint.info(prefix+'.embed.weight')['shape'][0]
layout=SimpleNamespace(layer_ids=(1,),num_embeddings=(rows,),head_dim=256,max_ngram_size=4,n_heads=8)
with module.set_dtype(torch.bfloat16),torch.device('meta'):
 engram=module.Engram(args,1,layout)
disk=DiskEngramEmbedding(checkpoint,prefix+'.embed')
engram.embed=disk
engram.wkv=checkpoint.linear(prefix+'.wkv',max_bytes=200<<20)
for name in ('q_weight','k_weight'):
 setattr(engram,name,torch.nn.Parameter(checkpoint.tensor(prefix+'.'+name,max_bytes=1<<20),requires_grad=False))
ids=((torch.arange(48,device='cuda').reshape(1,2,24)%8)*10000003).long()
torch.manual_seed(495)
x=torch.randn((1,2,4,5120),device='cuda',dtype=torch.bfloat16)
mask=torch.tensor([[True,False]],device='cuda')
with torch.inference_mode():actual=engram(x,ids,mask)
# Independent resident lookup values obtained from original safetensors headers.
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];headers={}
def read(name,offset,size):
 shard=index[name]
 with (root/shard).open('rb') as source:
  if shard not in headers:
   length=int.from_bytes(source.read(8),'little');headers[shard]=(length,json.loads(source.read(length)))
  length,header=headers[shard];start=header[name]['data_offsets'][0]
  source.seek(8+length+start+offset);data=source.read(size)
  assert len(data)==size;return data
reference=[]
for row in ids.cpu().flatten().tolist():
 w=torch.frombuffer(bytearray(read(prefix+'.embed.weight',row*256,256)),dtype=torch.float8_e4m3fn).float().tolist()
 s=read(prefix+'.embed.scale',row*8,8);assert 255 not in s
 reference.append([v*math.ldexp(1.,s[i//32]-127) for i,v in enumerate(w)])
class ResidentReference(torch.nn.Module):
 def __init__(self):
  super().__init__();self.register_buffer('rows',torch.tensor(reference,dtype=torch.bfloat16,device='cuda').reshape(1,2,24,256))
 def forward(self,indices):return self.rows
engram.embed=ResidentReference()
with torch.inference_mode():expected=engram(x,ids,mask)
assert torch.isfinite(actual.float()).all()
assert torch.equal(actual.view(torch.int16),expected.view(torch.int16))
assert torch.equal(actual[:,1].view(torch.int16),x[:,1].view(torch.int16))
assert disk.rows_read==8
result={'status':'PASS','source_identity':checkpoint.metadata['source_identity'],'module':'original layers.1 Engram.forward','native_dense_payload_bytes':engram.wkv.native_payload_bytes,'dense_weight_dtype':str(engram.wkv.weight.dtype),'unique_disk_rows':disk.rows_read,'disk_row_payload_bytes':8*264,'engram_output_bf16_values_exact':actual.numel(),'masked_token_is_unchanged':True,'scope':'Original released Engram dense weights and formula with disk-backed rows vs independent resident row oracle; not whole-model quality or TPS'}
disk.close();checkpoint.close()
print(json.dumps(result,indent=2))
