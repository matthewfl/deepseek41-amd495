"""Identify Torch four-way sum/softmax association; no full weights."""
import json
import torch

torch.manual_seed(4951017)
with torch.inference_mode():
 x=torch.randn(1,65536,4,4,device='cuda')*5
 reductions={
  'left':lambda t,d: ((t.select(d,0)+t.select(d,1))+t.select(d,2))+t.select(d,3),
  'adjacent':lambda t,d:(t.select(d,0)+t.select(d,1))+(t.select(d,2)+t.select(d,3)),
  'alternate':lambda t,d:(t.select(d,0)+t.select(d,2))+(t.select(d,1)+t.select(d,3)),
 }
 for dim in (-1,-2):
  expected=x.sum(dim)
  print(json.dumps(dict(operation='sum',dim=dim, differences={name:int((fn(x,dim)!=expected).sum()) for name,fn in reductions.items()})),flush=True)
 expected=x.softmax(-1)
 e=(x-x.amax(-1,keepdim=True)).exp()
 for name,fn in reductions.items():
  s=fn(e,-1).unsqueeze(-1)
  for mode,actual in (('div',e/s),('inv_mul',e*(1/s))):
   print(json.dumps(dict(operation='softmax',association=name,mode=mode,differences=int((actual!=expected).sum()),max_abs=float((actual-expected).abs().max()))),flush=True)
