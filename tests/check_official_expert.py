"""Run the original checkpoint Expert class through the native HIP bridge."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import torch
import ds41_official_kernels

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--catalog',type=Path,required=True)
p.add_argument('--probe',type=Path,required=True)
a=p.parse_args()
connection=sqlite3.connect(f'file:{a.catalog.resolve()}?mode=ro',uri=True)
root=Path(connection.execute("SELECT value FROM metadata WHERE key='source_root'").fetchone()[0])
sys.path.insert(0,str(root/'inference'))
sys.modules['kernel']=ds41_official_kernels
spec=importlib.util.spec_from_file_location('ds41_official_model',root/'inference/model.py')
model=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=model
spec.loader.exec_module(model)
# No full model allocation. The original Expert implementation and linear
# dispatch run unchanged; only the kernel provider is substituted.
with torch.device('meta'):
 expert=model.Expert(5120,2304,dtype=torch.float4_e2m1fn_x2,swiglu_limit=10)
def tensor(name,dtype):
 shard,offset,size,shape=connection.execute('SELECT shard,offset,bytes,shape FROM tensors WHERE name=?',(name,)).fetchone()
 with (root/shard).open('rb') as source:
  source.seek(offset);payload=source.read(size)
 assert len(payload)==size
 return torch.frombuffer(bytearray(payload),dtype=torch.uint8).view(dtype).reshape(json.loads(shape)).cuda()
for name in ('w1','w2','w3'):
 linear=getattr(expert,name)
 linear.weight=torch.nn.Parameter(tensor(f'layers.0.ffn.experts.0.{name}.weight',torch.float4_e2m1fn_x2),requires_grad=False)
 linear.scale=torch.nn.Parameter(tensor(f'layers.0.ffn.experts.0.{name}.scale',torch.float8_e8m0fnu),requires_grad=False)
 linear.weight.scale=linear.scale
with tempfile.TemporaryDirectory() as temp:
 folder=Path(temp)
 probe=subprocess.run([str(a.probe.resolve()),str(a.catalog.resolve()),str(folder)],check=True,capture_output=True,text=True)
 probe_result=json.loads(probe.stdout)
 def read(name):return torch.frombuffer(bytearray((folder/name).read_bytes()),dtype=torch.bfloat16).clone()
 x=read('input.bf16').reshape(1,5120).cuda()
 exact=0
 with torch.inference_mode():
  for i,weight in enumerate((0.0,.125,1.5)):
   route=torch.tensor([[weight]],dtype=torch.float32,device='cuda')
   actual=expert(x,route).cpu().flatten()
   expected=read(f'output-{i}.bf16')
   assert torch.equal(actual.view(torch.int16),expected.view(torch.int16)),f'official Expert mismatch for route {weight}'
   exact+=actual.numel()
 print(json.dumps({'status':'PASS','torch_version':torch.__version__,'source_identity':probe_result['source_identity'],'expert_sha256':probe_result['expert_sha256'],'official_model_sha256':hashlib.sha256((root/'inference/model.py').read_bytes()).hexdigest(),'routes':[0,.125,1.5],'bf16_outputs_exact':exact,'scope':'Original official Expert.forward and linear dispatch with packed native HIP operators; full Transformer attention, cache and serving not yet integrated'},indent=2))
