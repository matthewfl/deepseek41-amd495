import torch
import json
from ds41_attention_tiled import build_qk
case=torch.load('cache/attention-replay-case.pt',map_location='cpu',weights_only=True)
q,kv,sink,ids,_=[v.cuda() for v in case['before']]
out=torch.empty((*q.shape[:3],64),device='cuda',dtype=torch.float32)
build_qk(q.shape[2],q.shape[3])(q,kv,ids,out)
idx=ids.clamp_min(0).long()
selected=torch.gather(kv.unsqueeze(1).expand(-1,q.shape[1],-1,-1),2,idx.unsqueeze(-1).expand(-1,-1,-1,q.shape[-1])).float()
expected=torch.einsum('bshd,bskd->bshk',q.float(),selected)
valid=ids.ne(-1).unsqueeze(-2).expand_as(expected)
delta=out[...,:ids.shape[-1]][valid]-expected[valid]
print(json.dumps(dict(nmse=float(delta.square().sum()/expected[valid].square().sum()),max_abs=float(delta.abs().max()),actual=out[0,0,0,:8].tolist(),expected=expected[0,0,0,:8].tolist())),flush=True)

from ds41_attention_tiled import build_attention
out2=torch.empty_like(q)
build_attention(q.shape[2],q.shape[3],case['scale'],True)(q,kv,out2,sink,ids)
score=expected*case['scale']
score.masked_fill_(~valid,-torch.inf)
maximum=score.amax(-1).clamp_min(-1e30)
p=(score-maximum.unsqueeze(-1)).exp()
denom=p.sum(-1)+(sink-maximum).exp()
for name,actual,teacher in [('prob',out2[...,:ids.shape[-1]],p.to(torch.bfloat16)),('denom',out2[...,64],denom.to(torch.bfloat16)),('maximum',out2[...,65],maximum.to(torch.bfloat16))]:
    diff=actual.float()-teacher.float()
    print(json.dumps(dict(stage=name,nmse=float(diff.square().sum()/teacher.float().square().sum().clamp_min(1e-30)),max_abs=float(diff.abs().max()),actual=actual.flatten()[:8].tolist(),expected=teacher.flatten()[:8].tolist())),flush=True)
print('reference_captured_nmse', float((__import__('ds41_official_kernels').sparse_attn(q,kv,sink,ids,case['scale']).float()-case['before'][-1].cuda().float()).square().sum()/case['before'][-1].float().square().sum().cuda()))
