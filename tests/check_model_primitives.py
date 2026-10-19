"""Independent scalar checks for official-model bridge primitives."""
import json
import math
import struct
import torch
from ds41_official_kernels import fp4_act_quant, hc_split_sinkhorn, sparse_attn

torch.set_num_threads(1)
def f32(x):return struct.unpack('f',struct.pack('f',x))[0]
def bf16(x):return float(torch.tensor(x,dtype=torch.bfloat16))
# Exercise all signed FP4 midpoint ties, zero groups and both scale encodings.
values=[0.,-0.,.25,.75,1.25,1.75,2.5,3.5,5.,6.,-.25,-.75,-1.25,-1.75,-2.5,-3.5,-5.,-6.]
row=(values*2)[:32]
x=torch.tensor([row,[0.]*32,[-v for v in row],[v/32 for v in row],[v*17 for v in row]],dtype=torch.bfloat16,device='cuda')
table=[0.,.5,1.,1.5,2.,3.,4.,6.]
quant_cases=[]
for block_size in (16,32):
 for scale_dtype in (torch.float8_e8m0fnu,torch.float8_e4m3fn):
  packed,scales=fp4_act_quant(x,block_size=block_size,scale_dtype=scale_dtype)
  reference=[];decoded=[];expected_scales=[]
  for data in x.cpu().tolist():
   codes=[];out=[];row_scales=[]
   for start in range(0,len(data),block_size):
    block=data[start:start+block_size]
    maximum=max(abs(v) for v in block)
    if scale_dtype==torch.float8_e8m0fnu:
     normalized=f32(max(maximum,6*2**-126)*f32(1/6))
     power=math.ceil(math.log2(normalized));scale=2.**power
     row_scales.append(power+127)
    else:
     normalized=f32(max(maximum,6*2**-9)/6)
     scale=float(torch.tensor(normalized).to(torch.float8_e4m3fn).float())
     row_scales.append(int(torch.tensor(scale).to(torch.float8_e4m3fn).view(torch.uint8)))
    for v in block:
     scaled=max(-6,min(6,v/scale))
     c=min(range(8),key=lambda i:(abs(abs(scaled)-table[i]),i%2))
     negative=math.copysign(1.,scaled)<0
     codes.append(c|(8 if negative else 0));out.append(bf16((-table[c] if negative else table[c])*scale))
   reference.append([codes[i]|(codes[i+1]<<4) for i in range(0,32,2)])
   decoded.append(out);expected_scales.append(row_scales)
  assert torch.equal(packed.view(torch.uint8).cpu(),torch.tensor(reference,dtype=torch.uint8))
  assert torch.equal(scales.view(torch.uint8).cpu(),torch.tensor(expected_scales,dtype=torch.uint8))
  inplace=x.clone();returned=fp4_act_quant(inplace,block_size=block_size,inplace=True,scale_dtype=scale_dtype)
  assert returned is inplace
  expected=torch.tensor(decoded,dtype=torch.bfloat16)
  assert torch.equal(inplace.cpu().view(torch.int16),expected.view(torch.int16))
  quant_cases.append({'scale_dtype':str(scale_dtype),'block_size':block_size,'packed_bytes_exact':x.numel()//2,'dequantized_values_exact':x.numel()})

# Scalar double reference independent of tensor normalization/broadcasting.
hc=4;eps=1e-6;iters=7
mix=torch.tensor([[(i%19-9)/7 for i in range(24)] for _ in range(3)],dtype=torch.float32)
scale=torch.tensor([.3,-.5,.7]);base=torch.linspace(-1,1,24)
pre,post,comb=hc_split_sinkhorn(mix.unsqueeze(0).cuda(),scale.cuda(),base.cuda(),hc,iters,eps)
expected_pre=[];expected_post=[];expected_comb=[]
for row in mix.tolist():
 expected_pre.append([1/(1+math.exp(-(row[i]*float(scale[0])+float(base[i]))))+eps for i in range(hc)])
 expected_post.append([2/(1+math.exp(-(row[hc+i]*float(scale[1])+float(base[hc+i])))) for i in range(hc)])
 matrix=[]
 for j in range(hc):
  r=[row[2*hc+j*hc+k]*float(scale[2])+float(base[2*hc+j*hc+k]) for k in range(hc)]
  e=[math.exp(v-max(r)) for v in r];matrix.append([v/sum(e)+eps for v in e])
 for iteration in range(iters):
  if iteration:
   matrix=[[v/(sum(r)+eps) for v in r] for r in matrix]
  columns=[sum(matrix[j][k] for j in range(hc))+eps for k in range(hc)]
  matrix=[[matrix[j][k]/columns[k] for k in range(hc)] for j in range(hc)]
 expected_comb.append(matrix)
for got,ref in [(pre,expected_pre),(post,expected_post),(comb,expected_comb)]:
 assert torch.allclose(got.cpu().squeeze(0).double(),torch.tensor(ref,dtype=torch.float64),atol=2e-7,rtol=2e-6)

# Independently compute each query/head in Python, preserving per64 online
# maxima and the official BF16 rounding of unnormalized probabilities.
b,s,h,d,n,k=2,17,3,32,83,70
q=((torch.arange(b*s*h*d).reshape(b,s,h,d)%31-15)/16).to(torch.bfloat16)
kv=((torch.arange(b*n*d).reshape(b,n,d)%29-14)/16).to(torch.bfloat16)
idx=(torch.arange(b*s*k).reshape(b,s,k)*7%n).to(torch.int32)
idx[:,0]=-1;idx[:,:,::11]=-1
sink=torch.tensor([-2.,0.,3.]);factor=1/math.sqrt(d)
actual=sparse_attn(q.cuda(),kv.cuda(),sink.cuda(),idx.cuda(),factor).cpu()
expected=torch.empty_like(q)
for batch in range(b):
 for position in range(s):
  for head in range(h):
   query=q[batch,position,head].float().tolist();maximum=-1e30;denom=0.;out=[0.]*d
   for begin in range(0,k,64):
    keys=idx[batch,position,begin:begin+64].tolist()
    selected=[kv[batch,i].float().tolist() if i>=0 else [0.]*d for i in keys]
    score=[sum(a*v for a,v in zip(query,row))*factor if i>=0 else -math.inf for i,row in zip(keys,selected)]
    new_max=max(maximum,max(score));rescale=math.exp(maximum-new_max)
    probability=[math.exp(v-new_max) for v in score]
    denom=denom*rescale+sum(probability)
    rounded=[bf16(v) for v in probability]
    out=[v*rescale+sum(p*row[j] for p,row in zip(rounded,selected)) for j,v in enumerate(out)]
    maximum=new_max
   sink_exp=math.exp(float(sink[head])-maximum) if float(sink[head])-maximum<700 else math.inf
   expected[batch,position,head]=torch.tensor([v/(denom+sink_exp) for v in out],dtype=torch.bfloat16)
error=actual.float()-expected.float();nmse=float(error.square().sum()/expected.float().square().sum().clamp_min(1e-30))
assert torch.isfinite(actual.float()).all() and nmse<1e-5,(nmse,float(error.abs().max()))
assert (actual[:,0].float()==0).all()
assert torch.equal(sparse_attn(q.cuda(),kv.cuda(),sink.cuda(),idx[:,:,:0].cuda(),factor).cpu(),torch.zeros_like(q))
print(json.dumps({'status':'PASS','fp4_quantization':quant_cases,'hc_rows':3,'sinkhorn_iterations':iters,'attention_outputs':actual.numel(),'attention_nmse':nmse,'attention_bf16_exact':int((actual.view(torch.int16)==expected.view(torch.int16)).sum()),'attention_max_abs_error':float(error.abs().max()),'scope':'Scalar CPU math vs GPU PyTorch official-model bridge; includes chunk boundary, multiple key blocks, masks/all-invalid rows and sink; not NVIDIA TileLang parity or throughput'},indent=2))
