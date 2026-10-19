"""Independent CPU PyTorch format oracle; no model loading or GPU required."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import torch
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--fixture',required=True,type=Path)
a=p.parse_args()
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp)
 result=subprocess.run([str(a.fixture.resolve()),str(root)],capture_output=True,text=True,check=True)
 dims=json.loads(result.stdout);R,K,O=dims['rows'],dims['inputs'],dims['outputs']
 def read(name,dtype):return torch.frombuffer(bytearray((root/name).read_bytes()),dtype=dtype).clone()
 x=read('input.bf16',torch.bfloat16).float().reshape(R,K//32,32)
 maximum=x.abs().amax(-1).clamp_min(1e-4)
 normalized=maximum*(1.0/448.0)
 mantissa,exponent=torch.frexp(normalized)
 power=exponent-(mantissa==0.5).to(torch.int32)
 scale=torch.ldexp(torch.ones_like(maximum),power)
 codes=(x/scale.unsqueeze(-1)).clamp(-448,448).to(torch.float8_e4m3fn)
 actual=read('activations.fp8',torch.uint8)
 assert torch.equal(codes.view(torch.uint8).reshape(-1),actual),'activation codes differ'
 assert torch.equal((power+127).to(torch.uint8).reshape(-1),read('activation_scales.e8m0',torch.uint8)),'activation scales differ'
 midpoint=read('midpoints.f32',torch.float32)
 assert torch.equal(midpoint.to(torch.float8_e4m3fn).view(torch.uint8),read('rounded.fp8',torch.uint8)),'FP8 midpoint rounding differs'
 packed=read('weights.fp4',torch.uint8).reshape(O,K//2)
 table=torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6])
 weights=table[torch.stack([packed&15,packed>>4],dim=-1).long()].reshape(O,K//32,32)
 ws=read('weight_scales.e8m0',torch.uint8).int().reshape(O,K//32)-127
 scale_w=torch.ldexp(torch.ones(O,K//32),ws)
 partial=torch.einsum('rgi,ogi->rog',codes.float(),weights)
 reference=(partial*scale.unsqueeze(1)*scale_w.unsqueeze(0)).sum(-1).to(torch.bfloat16)
 output=read('output.bf16',torch.bfloat16).reshape(R,O)
 error=(output.float()-reference.float());nmse=float(error.square().sum()/reference.float().square().sum().clamp_min(1e-30))
 assert torch.isfinite(output.float()).all() and nmse<1e-6,(nmse,float(error.abs().max()))
 dense=read('dense_weights.fp8',torch.float8_e4m3fn).float().reshape(35,K//32,32)
 ds=read('dense_scales.e8m0',torch.uint8).int().reshape(2,K//32)-127
 dense_scale=torch.ldexp(torch.ones(2,K//32),ds).repeat_interleave(32,dim=0)[:35]
 dp=torch.einsum('rgi,ogi->rog',codes.float(),dense)
 dense_ref=(dp*scale.unsqueeze(1)*dense_scale.unsqueeze(0)).sum(-1).to(torch.bfloat16)
 dense_out=read('dense_output.bf16',torch.bfloat16).reshape(R,35)
 de=dense_out.float()-dense_ref.float()
 dnmse=float(de.square().sum()/dense_ref.float().square().sum().clamp_min(1e-30))
 assert torch.isfinite(dense_out.float()).all() and dnmse<1e-6,(dnmse,float(de.abs().max()))
 print(json.dumps({'status':'PASS','fp8_dense_outputs':R*35,'fp8_dense_bf16_exact':bool(torch.equal(dense_out.view(torch.int16),dense_ref.view(torch.int16))),'fp8_dense_nmse':dnmse,'torch_version':torch.__version__,'activation_values_exact':R*K,'activation_scales_exact':R*K//32,'midpoint_rounding_cases_exact':len(midpoint),'fp4_projection_outputs':R*O,'bf16_output_exact':bool(torch.equal(output.view(torch.int16),reference.view(torch.int16))),'output_nmse':nmse,'output_max_abs_error':float(error.abs().max()),'scope':'CPU PyTorch independent quantization and packed FP4 operator comparison; not full model or NVIDIA TileLang bit parity'},indent=2))
