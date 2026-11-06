#!/usr/bin/env python3
"""Bounded actual fragment extraction and host-only frozen WMMA control."""
import pathlib,json,re,hashlib,ctypes,struct,numpy as np,subprocess,fcntl,os
repo=pathlib.Path(__file__).resolve().parents[1];cache=pathlib.Path.home()/'.cache/ds41-runs';root=cache/'actual-prefill-roster-v1';snap=root/'snapshot/layer8-position2048';out=cache/'raw-wmma-actual-operands-v1';out.mkdir(exist_ok=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();payloads=json.loads((root/'baseline-layer8/payloads.json').read_text());part=next(x for x in payloads['parts'] if x['role']=='gate');weight=pathlib.Path(part['path']);assert sha(weight)==part['sha256']
f=np.fromfile(snap/'formats.u8',np.uint8);bounds=np.fromfile(snap/'bounds.i32','<i4');ids=np.fromfile(snap/'ids-src.i32','<i4');expert=max([e for e in range(384) if f[e]==16 and bounds[e+1]-bounds[e]>=16],key=lambda e:(bounds[e+1]-bounds[e],-e));tokens=ids[bounds[expert]:bounds[expert]+16];assert len(set(tokens))==16
libpath=cache/'ffn-expert-parity-v1/runtime/libggml-base.so.0';lib=ctypes.CDLL(str(libpath));lib.dequantize_row_iq2_xxs.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64];lib.ggml_fp32_to_bf16_row_ref.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64]
common=(repo/'runtime/deps/llama.cpp/ggml/src/ggml-common.h').read_text()
def table(n):return [int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\d+',common.split(' '+n+',',1)[1].split(')',1)[1].split('GGML_TABLE_END',1)[0])]
grid=table('iq2xxs_grid');sign=table('ksigns_iq2xs');assert len(grid)==256 and len(sign)==128
X=np.memmap(snap/'compact-input.bf16',dtype='<u2',mode='r',shape=(8192,5120));W=np.memmap(weight,dtype=np.uint8,mode='r',shape=(384,2304,1320));a=np.empty((4,16,16),dtype='<u2');b=np.empty_like(a)
for ch in range(16):
 packed=np.asarray(W[expert,ch]).copy();decoded=np.empty(5120,np.float32);canonical=np.empty(5120,np.uint16);lib.dequantize_row_iq2_xxs(packed.ctypes.data,decoded.ctypes.data,5120);lib.ggml_fp32_to_bf16_row_ref(decoded.ctypes.data,canonical.ctypes.data,5120)
 # Independent byte/half/F32 arithmetic and RNE BF16 for the selected K64.
 scale=struct.unpack('<e',packed[:2].tobytes())[0]
 for k in range(64):
  group=k//32;il=k%32//8;j=k%8;codes,aux=struct.unpack_from('<II',packed,2+group*8);g=(grid[(codes>>(il*8))&255]>>(j*8))&255;sgn=sign[(aux>>(il*7))&127];d=np.float32(np.float32(scale)*np.float32(.5+(aux>>28)))*np.float32(.25);v=np.float32(np.float32(d*g)*(-1 if sgn&(1<<j) else 1));u=struct.unpack('<I',struct.pack('<f',v))[0];bf=((u+0x7fff+((u>>16)&1))>>16)&65535;assert bf==int(canonical[k]);b[k//16,ch,k%16]=bf
for r in range(4):a[r]=np.asarray(X[tokens,r*16:r*16+16])
packed=np.empty((4,16,32),dtype='<u2');packed[:,:,:16]=a;packed[:,:,16:]=b;assert packed.nbytes==4096 and np.any(a) and np.any(b);(out/'actual-fragments.bf16').write_bytes(packed.tobytes())
def stats(bits):
 u=bits.reshape(-1);ex=(u>>7)&255;ma=u&127;v=(u.astype(np.uint32)<<16).view(np.float32);nz=np.abs(v[v!=0]);return {'words':len(u),'distinct_values':len(np.unique(u)),'zeros':int(np.sum((u&32767)==0)),'subnormals':int(np.sum((ex==0)&(ma!=0))),'nonfinite':int(np.sum(ex==255)),'abs_min_nonzero':float(nz.min()),'abs_max':float(nz.max()),'distinct_mantissas':len(np.unique(ma)),'mantissa_popcount_histogram':{str(i):int(sum(int(x).bit_count()==i for x in ma)) for i in range(8)}}
assert stats(a)['nonfinite']==stats(b)['nonfinite']==0
# Original xorshift dyadic varied generation, byte-for-byte in original host run.
state=0x1234abcd;dy=np.empty(2048,'<u2')
for i in range(2048):
 state^=(state<<13)&0xffffffff;state^=state>>17;state^=(state<<5)&0xffffffff;state&=0xffffffff;v=np.float32((state%17-8)/16);dy[i]=struct.unpack('<I',struct.pack('<f',v))[0]>>16
(out/'dyadic-fragments.bf16').write_bytes(dy.tobytes());manifest={'provenance':payloads['label'],'live_weights_authenticated':False,'selection_rule':'largest observed format16 routedcount, lowerexpert tie; first16 routedtokens, gatechannels0..15, ascendingK16 offsets0,16,32,48 ofK64=0; no search','expert':int(expert),'routed_count':int(bounds[expert+1]-bounds[expert]),'tokens':tokens.tolist(),'gate_channels':list(range(16)),'K16_offsets':[0,16,32,48],'A':'actual captured compact activation token rows FIRST WMMA operand','B':'canonical IQ2 baseline gate channel rows SECOND WMMA operand','shape':[4,16,32],'payload_sha256':sha(out/'actual-fragments.bf16'),'dyadic_payload_sha256':sha(out/'dyadic-fragments.bf16'),'CPU_manual_vs_canonical_BF16_words':1024,'CPU_decoder_library_sha256':sha(libpath),'input_sha256':sha(snap/'compact-input.bf16'),'gate_sha256':part['sha256'],'snapshot_files_sha256':{n:sha(snap/n) for n in ['manifest.json','formats.u8','bounds.i32','ids-src.i32']},'statistics':{'actual_A':stats(a),'actual_B':stats(b),'dyadic':stats(dy)}};(out/'fragments.json').write_text(json.dumps(manifest,indent=2)+'\n')
source=pathlib.Path('/home/llm-server/ds41-iq2-bf16-gu-control/bench/raw_wmma_entropy.cpp').read_text();prefix=source[:source.index('static void run(')];(out/'probe.cpp').write_text(prefix+(repo/'bench/raw_wmma_actual_host.inc').read_text());cmd=['/opt/rocm/bin/hipcc','-O3','--offload-arch=gfx1151','-std=c++20','--save-temps',str(out/'probe.cpp'),'-o',str(out/'probe')]
with (cache.parent/'ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w') as log:subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'))
frozen=cache/'raw-wmma-entropy-steady/raw-wmma-entropy.0.hipv4-amdgcn-amd-amdhsa--gfx1151'
for name,path in [('baseline',frozen),('candidate',out/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out')]:subprocess.run(['/opt/rocm/llvm/bin/llvm-objcopy','--dump-section',f'.text={out/name}.text',str(path)],check=True)
assert (out/'baseline.text').read_bytes()==(out/'candidate.text').read_bytes();plan={'compile':cmd,'source_sha256':sha(out/'probe.cpp'),'binary_sha256':sha(out/'probe'),'device_text_sha256':sha(out/'candidate.text'),'device_text_equal':True,'executable':'probe','arguments':[str(out)],'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps({'plan':plan,'fragments':manifest},indent=2))
