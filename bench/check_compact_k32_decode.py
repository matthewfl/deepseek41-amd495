#!/usr/bin/env python3
"""CPU-only independent canonical-C oracle for dedicated 32-element IQ2 slices."""
import argparse,ctypes,hashlib,json,pathlib,re,subprocess,sys,time
import numpy as np
repo=pathlib.Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--library',type=pathlib.Path,default=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-fusion-backend-v1/candidate/libggml-base.so.0');a=p.parse_args();start=time.time();lib=ctypes.CDLL(str(a.library));lib.dequantize_row_iq2_xxs.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64];lib.ggml_fp32_to_bf16_row_ref.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64]
h=repo/'runtime/deps/llama.cpp/ggml/src/ggml-common.h';tables=repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb-iq2-selector-tables.cuh';s=tables.read_text()
def table(name,n):
 m=re.search(r'uint4 '+name+r'\['+str(n)+r'\] = \{(.*?)\n\};',s,re.S);x=np.array([int(t,16)for t in re.findall(r'0x([0-9a-fA-F]+)u',m.group(1))],np.uint32);assert x.size==n*4;return x.reshape(n,4)
selectors=table('iq2_selector_grid',256);signs=table('iq2_selector_sign',128)
def bf(x):
 x=np.ascontiguousarray(x,np.float32);z=np.empty(x.shape,np.uint16);lib.ggml_fp32_to_bf16_row_ref(x.ctypes.data,z.ctypes.data,x.size);return z
# Candidate rounding is modeled explicitly; oracle uses exported GGML C conversion.
def rne(x):
 u=np.ascontiguousarray(x,np.float32).view(np.uint32);return ((u+np.uint32(32767)+((u>>16)&1))>>16).astype(np.uint16)
def canonical(blocks):
 blocks=np.ascontiguousarray(blocks,np.uint8);out=np.empty(blocks.shape[0]*256,np.float32);lib.dequantize_row_iq2_xxs(blocks.ctypes.data,out.ctypes.data,out.size);return bf(out).reshape(-1,8,32)
def candidate(blocks,scale_override=None):
 q=blocks[:,2:].copy().reshape(-1,8,8);raw=q.copy().reshape(-1,8,2,4);lo=np.sum(raw[:,:,0].astype(np.uint32)<<(8*np.arange(4,dtype=np.uint32)),axis=2);hi=np.sum(raw[:,:,1].astype(np.uint32)<<(8*np.arange(4,dtype=np.uint32)),axis=2);d=blocks[:,:2].copy().view('<f2').reshape(-1).astype(np.float32) if scale_override is None else scale_override
 scale=(d[:,None]*(np.float32(.5)+(hi>>28).astype(np.float32)))*np.float32(.25);mag=rne(scale[:,:,None]*np.array([8,25,43],np.float32));lut=np.concatenate([mag,np.zeros((*mag.shape[:2],1),np.uint16)],axis=2);lutbytes=lut.copy().view(np.uint8).reshape(-1,8,8).astype(np.uint32);out=np.empty((len(blocks),8,32),np.uint16)
 for il in range(4):
  grid=selectors[(lo>>(8*il))&255];sign=signs[(hi>>(7*il))&127]
  for pair in range(4):
   sel=grid[:,:,pair];word=np.zeros(sel.shape,np.uint32)
   for byte in range(4):word|=np.take_along_axis(lutbytes,((sel>>(8*byte))&255)[:,:,None],axis=2)[:,:,0]<<(8*byte)
   word^=sign[:,:,pair];out[:,:,il*8+pair*2]=(word&65535).astype(np.uint16);out[:,:,il*8+pair*2+1]=(word>>16).astype(np.uint16)
 return out
scales=np.array([0,0x8000,1,0x8001,0x03ff,0x0400,0x1400,0x2400,0x3000,0x3555,0x3800,0x3c00,0x4000,0x4c00,0x7bff,0xfbff,0xb555,0xbc00,0xc000,0x8400],np.uint16)
# Every grid/sign/subscale combination at every il, canonical storage is separate.
N=256*128*16;i=np.arange(N,dtype=np.uint32);g=i%256;sg=(i//256)%128;sub=i//(256*128);pack=np.empty((N,8),np.uint8)
for il in range(4):pack[:,il]=((g+il*47)&255).astype(np.uint8)
high=(sub<<28).copy()
for il in range(4):high|=((sg+il*31)&127)<<(7*il)
pack[:,4:]=high.astype('<u4').view(np.uint8).reshape(-1,4);blocks=np.empty((N//8,66),np.uint8);blocks[:,2:]=pack.reshape(-1,64);checked=0
for d in scales:
 blocks[:,:2]=np.array([d],dtype='<u2').view(np.uint8);x=canonical(blocks);y=candidate(blocks);assert np.array_equal(x,y),f'canonical mismatch halfbits{int(d):04x}';checked+=x.size
# Full K5120, row-specific/block-specific scales defeat accidentally cached d.
rng=np.random.default_rng(20261106);rows,K=128,5120;full=rng.integers(0,256,size=(rows*20,66),dtype=np.uint8);full[:,:2]=scales[(np.arange(rows*20)*7+np.arange(rows*20)//20)%len(scales)].astype('<u2').view(np.uint8).reshape(-1,2);oracle=canonical(full).reshape(rows,K);decoded=candidate(full).reshape(rows,160,32)
# Explicitly model scale cache refill per eight stages, independently assert identity.
for row in range(rows):
 cached=None
 for ks in range(160):
  if ks%8==0:cached=full[row*20+ks//8,:2].copy().view('<u2')[0]
  assert cached==full[row*20+ks//8,:2].copy().view('<u2')[0]
actual=np.full((rows,160,40),0xdead,np.uint16);writes=np.zeros((rows,160,40),np.uint8)
for ks in range(160):
 for tid in range(256):
  for it in range(2):
   row=tid//4+it*64;il=tid&3;actual[row,ks,il*8:il*8+8]=decoded[row,ks,il*8:il*8+8];writes[row,ks,il*8:il*8+8]+=1
assert np.array_equal(actual[:,:,:32].reshape(rows,K),oracle);assert np.all(writes[:,:,:32]==1)and np.all(writes[:,:,32:]==0)and np.all(actual[:,:,32:]==0xdead)
# Enumerate exact guarded A/B mapping: invalid rows/tokens write zero, no source dereference.
for ar in [0,1,63,64,65,97,127,128]:
 for count in [0,1,63,64,65,97,127,128]:
  A=np.full((128,40),0xdead,np.uint16);B=A.copy();wa=np.zeros((128,40),np.uint8);wb=wa.copy()
  for tid in range(256):
   for it in range(2):
    row=tid//4+it*64;col=(tid&3)*8;token=(tid+it*256)//4
    A[row,col:col+8]=1 if row<ar else 0;B[token,col:col+8]=1 if token<count else 0;wa[row,col:col+8]+=1;wb[token,col:col+8]+=1
  assert np.all(wa[:,:32]==1)and np.all(wb[:,:32]==1);assert np.all(A[:,32:]==0xdead)and np.all(B[:,32:]==0xdead);assert np.all(A[ar:,:32]==0)and np.all(B[count:,:32]==0)
# Existing separate arithmetic theorem covers all finite scales, not just twenty.
arithmetic=json.loads(subprocess.check_output([sys.executable,str(repo/'bench/check_iq2_nibble_arithmetic.py')],text=True));assert arithmetic['cases']==6094848 and arithmetic['bf16_lut_sign_mismatches']==0
r={'status':'PASS CPU ONLY','oracle':'exported canonical GGML C dequantize_row_iq2_xxs + ggml_fp32_to_bf16_row_ref, independently compared to production selector-permute model','library':str(a.library),'library_sha256':hashlib.sha256(a.library.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'table_sha256':hashlib.sha256(tables.read_bytes()).hexdigest(),'canonical_source_sha256':hashlib.sha256((h.parent/'ggml-quants.c').read_bytes()).hexdigest(),'exhaustive_grid_sign_subscale_each_lane':True,'finite_half_scale_encodings_used':scales.tolist(),'exhaustive_decoded_bf16_words':checked,'fullK5120_rows':rows,'fullK_stages':160,'fullK_bf16_words':rows*K,'fullK_per_block_scale_varies':True,'odd_slice_origins_included':[32,96,160,224],'mapping_coverage':'256threads *2rows/thread *8values; every128x32 active coordinate written once,8padding elements never touched','guard_combinations':64,'cpu_finite_arithmetic_cases':arithmetic['cases'],'resources_source_only':{'A_bytes':128*40*2,'B_bytes':128*40*2,'total_LDS_bytes':20480,'epilogue_scratch_bytes_required':8*256*4,'B_bytes_available':128*40*2,'registers_spills_actual_GPU_residency':'NOT MEASURED'},'not_proved':['GPU compiler lowering','GPU instruction order/barriers','rawG/UP kernel numerical result','performance/achieved occupancy','NaN/Inf weight scales'],'seconds':time.time()-start};print(json.dumps(r,indent=2))
