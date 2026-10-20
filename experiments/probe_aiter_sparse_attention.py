"""Weight-free direct AITER Triton fallback probe; no aiter extensions imported.

First-pass feasibility only: upstream scales Q before F16 rounding, unlike
current GGML WMMA's post-dot scaling. This is recorded, not precision parity.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import torch

p = argparse.ArgumentParser()
p.add_argument('--tokens', type=int, default=17)
p.add_argument('--block-h', type=int, default=16)
p.add_argument('--block-k', type=int, default=64)
p.add_argument('--warps', type=int, default=4)
p.add_argument('--repetitions', type=int, default=5)
p.add_argument('--output', type=Path)
a = p.parse_args()
root = Path('/home/llm-server/llm-lab/src/aiter-attention-review')
leaf = 'aiter.ops.triton.utils._triton.kernel_repr'
for i in range(1, len(leaf.split('.'))):
    name = '.'.join(leaf.split('.')[:i])
    sys.modules[name] = types.ModuleType(name)
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
load(leaf, root/'aiter/ops/triton/utils/_triton/kernel_repr.py')
source = root/'aiter/ops/triton/_triton_kernels/attention/pa_decode_sparse.py'
k = load('aiter_sparse_probe_kernel', source)._pa_decode_sparse
torch.manual_seed(148)
T,H,D,R = a.tokens,64,512,640
rows = 65536//4 + 128 + T
q32 = torch.randn((T,H,D), device='cuda', dtype=torch.float32)*.5
q = q32.half()
kv = torch.randn((rows,D), device='cuda', dtype=torch.float16)*.5
sink = torch.linspace(-1,1,H,device='cuda')
# The 128-row moving window plus 512 sparse history rows; row order is
# nontrivial, distinct per query, and bounded within the real 64K prefix.
t = torch.arange(T,device='cuda',dtype=torch.int32)[:,None]
raw = 16384 + t + torch.arange(128,device='cuda',dtype=torch.int32)[None,:]
selected = (t*31 + torch.arange(512,device='cuda',dtype=torch.int32)[None,:]*37)%16384
idx = torch.cat((raw,selected),dim=1).contiguous().flatten()
ptr = torch.arange(T+1,device='cuda',dtype=torch.int32)*R
out = torch.empty((T,H,D),device='cuda',dtype=torch.float32)
dummy = torch.empty(1,device='cuda')
scale = D**-.5
def run():
    return k[(T,(H+a.block_h-1)//a.block_h,1)](
        q,kv,dummy,idx,ptr,dummy,dummy,dummy,sink,out,rows,
        *q.stride(),*kv.stride(),0,
        0,0,0,0,0,0,0,0,0,0,*out.stride(),
        H,D,1,scale,BLOCK_H=a.block_h,BLOCK_D=D,BLOCK_K=a.block_k,
        HAS_INVALID=False,QUANT_KV=False,GROUP_SIZE=64,NUM_GROUPS=0,
        USE_EXP2=False,num_warps=a.warps,num_stages=1,waves_per_eu=1)
compiled=run()
torch.cuda.synchronize()
errors=[]
for token in sorted(set((0,T//2,T-1))):
    v=kv[idx[token*R:(token+1)*R].long()].double()
    # Exactly upstream's pre-scaled F16 Q operand; softmax/PV use FP32
    # accumulation but P rounds F16, so a small discrepancy is expected.
    qs=(q[token].float()*scale).half().double()
    scores=qs@v.T
    weights=torch.softmax(torch.cat((scores,sink.double()[:,None]),dim=1),dim=1)[:,:R]
    ref=weights@v
    err=out[token].double()-ref
    errors.append(dict(token=token,max_abs=err.abs().max().item(),nmse=(err.square().sum()/ref.square().sum()).item()))
assert all(x['nmse']<1e-5 and x['max_abs']<.001 for x in errors),errors
for _ in range(2):run()
start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(a.repetitions):run()
end.record();end.synchronize()
ms=start.elapsed_time(end)/a.repetitions
report=dict(tokens=T,heads=H,dim=D,selected_rows=R,block_h=a.block_h,block_k=a.block_k,warps=a.warps,ms=ms,errors=errors,out_dtype=str(out.dtype),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),torch=torch.__version__,triton=__import__('triton').__version__,q_scale='upstream pre-scaled F16; NOT GGML parity',includes_rope=False,metadata=compiled.metadata._asdict(),n_regs=compiled.n_regs,n_spills=compiled.n_spills)
if a.output:
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,default=str)+'\n')
    a.output.with_suffix('.amdgcn').write_text(compiled.asm['amdgcn'])
print(json.dumps(report,indent=2,default=str),flush=True)
