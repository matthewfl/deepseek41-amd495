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
from ds41_store import NativeStore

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
store=NativeStore(a.catalog)
cache=store.cache(18800640,workers=2)
expert_id=('main',0,0)
future=cache.request(expert_id)
loaded=future.result();future.close()
assert cache.publish([expert_id])
snapshot=cache.snapshot([expert_id])
selected=snapshot.expert(expert_id);loaded.close()
source_metadata=selected.part('w1','weight').metadata
for name in ('w1','w2','w3'):
 linear=getattr(expert,name)
 weight=selected.part(name,'weight').tensor(device='cuda').view(torch.float4_e2m1fn_x2)
 scales=selected.part(name,'scale').tensor(device='cuda')
 linear.weight=torch.nn.Parameter(weight,requires_grad=False)
 linear.scale=torch.nn.Parameter(scales,requires_grad=False)
 linear.weight.scale=linear.scale
selected.close();snapshot.close();cache.set_budget(0)
assert cache.stats()['resident_bytes']==0
store.close()
with tempfile.TemporaryDirectory() as temp:
 folder=Path(temp)
 probe=subprocess.run([str(a.probe.resolve()),str(a.catalog.resolve()),str(folder)],check=True,capture_output=True,text=True)
 probe_result=json.loads(probe.stdout)
 assert source_metadata['sha256']==probe_result['expert_sha256']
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
 print(json.dumps({'status':'PASS','torch_version':torch.__version__,'source_identity':probe_result['source_identity'],'expert_sha256':probe_result['expert_sha256'],'official_model_sha256':hashlib.sha256((root/'inference/model.py').read_bytes()).hexdigest(),'routes':[0,.125,1.5],'native_cache_cpu_payload_after_upload':cache.stats()['resident_bytes'],'native_cache_loader_calls':cache.stats()['loader_calls'],'bf16_outputs_exact':exact,'scope':'Original official Expert.forward using async native C++ cache, snapshot and packed native HIP operators; CPU staging released before execution; full-model adaptive GPU cache and serving not integrated'},indent=2))
