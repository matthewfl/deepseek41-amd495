import argparse,json,subprocess,tempfile
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--fixture',required=True,type=Path);a=p.parse_args();torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp);d=json.loads(subprocess.check_output([str(a.fixture.resolve()),str(root)],text=True));r,h=d['rows'],d['hidden']
 def read(name,dtype):return torch.frombuffer(bytearray((root/name).read_bytes()),dtype=dtype).clone()
 gate=read('gate.bf16',torch.bfloat16).float().reshape(r,h).clamp_max(10)
 up=read('up.bf16',torch.bfloat16).float().reshape(r,h).clamp(-10,10)
 route=read('routing.f32',torch.float32)
 expected=(route[:,None]*(torch.nn.functional.silu(gate)*up)).to(torch.bfloat16)
 actual=read('hidden.bf16',torch.bfloat16).reshape(r,h)
 assert torch.equal(actual.view(torch.int16),expected.view(torch.int16)),'routed SwiGLU BF16 differs'
 x=expected.float().reshape(r,h//32,32);maximum=x.abs().amax(-1).clamp_min(1e-4);m,e=torch.frexp(maximum*(1.0/448));power=e-(m==.5).int();scale=torch.ldexp(torch.ones_like(maximum),power)
 q=(x/scale[...,None]).clamp(-448,448).to(torch.float8_e4m3fn)
 assert torch.equal(q.view(torch.uint8).flatten(),read('hidden.fp8',torch.uint8))
 assert torch.equal((power+127).to(torch.uint8).flatten(),read('hidden_scales.e8m0',torch.uint8))
 print(json.dumps({'status':'PASS','torch_version':torch.__version__,'bf16_swiglu_exact':r*h,'down_activation_codes_exact':r*h,'down_activation_scales_exact':r*h//32,'routing_weights':route.tolist(),'scope':'CPU independent routed/clamped SwiGLU and down activation quantization; includes negative gates, clamps, fractional/zero routing'},indent=2))
