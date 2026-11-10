#!/usr/bin/env python3
"""Actual checkpoint official vision.py BF16/math-SDPA reference; vision only."""
import argparse, importlib.util,json,pathlib,time
import numpy as np
import torch
from safetensors import safe_open
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--height',type=int,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
torch.set_num_threads(16)
spec=importlib.util.spec_from_file_location('official_vision',a.checkpoint/'inference/vision.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
from types import SimpleNamespace
args=SimpleNamespace(vision_patch_size=14,vision_dim=1024,vision_n_heads=16,vision_inter_dim=2816,vision_n_layers=32,vision_downsample_ratio=3,vision_rope_theta=10000,dim=5120)
vision=v.ViT(args).to(dtype=torch.bfloat16);aligner=v.Aligner(args).to(dtype=torch.bfloat16)
index=json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map'];states={'vision':{},'aligner':{}}
for shard in sorted(set(index.values())):
 keys=[k for k,s in index.items() if s==shard and (k.startswith('vision.')or k.startswith('aligner.'))]
 if not keys:continue
 with safe_open(a.checkpoint/shard,framework='pt',device='cpu')as f:
  for k in keys: prefix,name=k.split('.',1);states[prefix][name]=f.get_tensor(k)
vision.load_state_dict(states['vision'],strict=True);aligner.load_state_dict(states['aligner'],strict=True)
vision=vision.to(a.device).eval();aligner=aligner.to(a.device).eval();del states
torch.set_default_device(a.device)
report={'torch':torch.__version__,'hip':torch.version.hip,'device':a.device,'attention':'SDPBackend.MATH','stages':{}}
def compare(name,out):
 x=out.detach().float().cpu().numpy().reshape(-1);path=a.output/(name+'.f32')
 if not path.exists():return
 y=np.fromfile(path,np.float32);assert x.shape==y.shape,(name,x.shape,y.shape)
 d=x.astype(np.float64)-y;den=np.dot(x.astype(np.float64),x.astype(np.float64));m={'words':len(x),'finite':bool(np.isfinite(x).all()and np.isfinite(y).all()),'nmse':float(np.dot(d,d)/max(den,1e-30)),'maxabs':float(np.max(np.abs(d))),'equal_fraction':float(np.mean(x==y))};report['stages'][name]=m;print(name,m,flush=True)
 return None
vision.patch_embed.register_forward_hook(lambda m,i,o:compare('patch_embed',o))
for i,b in enumerate(vision.blocks): b.register_forward_hook(lambda m,inp,o,j=i:compare('block'+str(j),o))
vision.blocks[0].norm1.register_forward_hook(lambda m,i,o:compare('block0.norm1',o));vision.blocks[0].attn.wqkv.register_forward_hook(lambda m,i,o:compare('block0.qkv',o));vision.norm.register_forward_hook(lambda m,i,o:compare('features',o));aligner.w1.register_forward_hook(lambda m,i,o:compare('aligner.w1',o))
x=torch.from_numpy(np.fromfile(a.output/'patches.f32',np.float32).copy()).reshape(a.height*a.width,3,14,14).to(a.device,torch.bfloat16)
start=time.monotonic()
with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
 features=vision(x,a.height,a.width);embeddings=aligner(features,a.height,a.width);compare('embeddings',embeddings)
report['reference_seconds']=time.monotonic()-start;report['finite']=all(x['finite']for x in report['stages'].values());(a.output/'reference.json').write_text(json.dumps(report,indent=2));assert report['finite'];print('REFERENCE_COMPLETE',report['reference_seconds'],flush=True)
