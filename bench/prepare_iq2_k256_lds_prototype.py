#!/usr/bin/env python3
"""SOURCE ONLY one compressed K256/LDS prototype; never builds/runs."""
from pathlib import Path
import hashlib,json,shutil
cache=Path.home()/'.cache/ds41-runs';old=cache/'iq2-selector-scale-reuse-varying-v2';out=cache/'iq2-k256-compressed-lds-source-v1';out.mkdir(exist_ok=False);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();assert sha(old/'selector-gu.cu')==p['source_sha256'];assert sha(old/'fixture.inc')==p['fixture_sha256'];s=(old/'selector-gu.cu').read_text();h=(old/'fixture.inc').read_text()
a=s.index('void selector_scale_reuse_tile_gemm_glu(');a=s.rfind('template <',0,a);b=s.index('\n__global__ void __launch_bounds__(256,1) selector_scale_reuse_gu(',a);qualified=s[a:b];math=qualified[qualified.index('    v8f accg[TM][TN], accu[TM][TN];'):];math=math.replace('MMB_LDS_STRIDE','K256_LDS_STRIDE').replace('K / MMB_BK','K / 32').replace('kk<MMB_BK','kk<32')
needle='    load_regs(0); store_lds(); __syncthreads();';assert math.count(needle)==1;math=math.replace(needle,'''    // One full original block primes bank0 before its first K32 decode.
    for(int slot=0;slot<4;slot++){raw_load(0,slot);raw_publish(0,slot);}
    __syncthreads();
    load_B(0);decode_slice(0);store_B();__syncthreads();''')
needle='        if (ks + 1 < nks) load_regs(ks + 1);';assert math.count(needle)==1;math=math.replace(needle,'''        const int block=ks>>3,slot=ks&7;
        const bool copy_next=slot<4 && block+1<K/256;
        if(copy_next)raw_load(block+1,slot);
        if(ks+1<nks)load_B(ks+1);''')
needle='        if (ks + 1 < nks) store_lds();';assert math.count(needle)==1;math=math.replace(needle,'''        // All old decoded consumers retired before either overwrite or bank flip.
        if(copy_next)raw_publish((block+1)&1,slot);
        if(ks+1<nks){decode_slice(ks+1);store_B();}''')
preamble=r'''
struct __align__(16) Iq2K256RawBank { uint4 qs[1024]; uint16_t d[256]; };
static_assert(sizeof(Iq2K256RawBank)==16896,"exact original block byte capacity");
static_assert(2*sizeof(Iq2K256RawBank)+3*128*40*2==64512,"two raw banks, ONE decoded A/A/B bank");
template<typename XRowFn,typename DRowFn>
__device__ __forceinline__ void iq2_k256_lds_tile_glu(
 const uint8_t*Wg,const uint8_t*Wu,size_t wrow_bytes,int a_rows,const uint16_t*Xh,int K,XRowFn xrow,
 float*D,uint16_t*Dh,bool store_f32,int M,DRowFn drow,int m0,int n_cols,
 uint16_t*Ag,uint16_t*Au,uint16_t*Bs,Iq2K256RawBank*raw,float limit){
 constexpr int BM=128,BN=128,WTM=32,WTN=64,WTYPE=32+GGML_TYPE_IQ2_XXS,K256_LDS_STRIDE=40;
 constexpr bool TAIL=true,DS4=true;constexpr int WAVES_M=4,TM=2,TN=4;
 const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,wm=wave%WAVES_M,wn=wave/WAVES_M;
 const float*native_routing=nullptr; // unused constexpr-native epilogue branch from exact helper
 uint2 copy0,copy1;uint16_t copy_d=0;uint4 bst[2];int brow[2];half gd[2],ud[2];
#pragma unroll
 for(int i=0;i<2;i++){const int c=tid+i*256;brow[i]=xrow(c/4);}
 auto raw_load=[&](int block,int slot){
  const int rr=tid/4+slot*64,row=rr&127,chunk=tid&3;
  copy0=copy1=make_uint2(0,0);copy_d=0;
  if(row<a_rows){
   const uint8_t*w=rr<128?Wg:Wu;
   const auto*p=reinterpret_cast<const block_iq2_xxs*>(w+size_t(row)*wrow_bytes)+block;
   const uint16_t*q=p->qs+chunk*8;
   // Each eight-byte read is original four-u16 construction, source alignment TWO.
   copy0=make_uint2(uint32_t(q[0])|(uint32_t(q[1])<<16),uint32_t(q[2])|(uint32_t(q[3])<<16));
   copy1=make_uint2(uint32_t(q[4])|(uint32_t(q[5])<<16),uint32_t(q[6])|(uint32_t(q[7])<<16));
   if(chunk==0)copy_d=__builtin_bit_cast(uint16_t,p->d);
  }
 };
 auto raw_publish=[&](int bank,int slot){
  const int rr=tid/4+slot*64,chunk=tid&3,physical=chunk^((rr>>1)&3);
  raw[bank].qs[rr*4+physical]=make_uint4(copy0.x,copy0.y,copy1.x,copy1.y);
  if(chunk==0)raw[bank].d[rr]=copy_d;
 };
 auto load_B=[&](int stage){
#pragma unroll
  for(int i=0;i<2;i++){const int c=tid+i*256,off=(c&3)*8;bst[i]=brow[i]>=0?*(const uint4*)(Xh+size_t(brow[i])*K+stage*32+off):make_uint4(0,0,0,0);}
 };
 auto store_B=[&](){
#pragma unroll
  for(int i=0;i<2;i++){const int c=tid+i*256;*(uint4*)(Bs+(c/4)*K256_LDS_STRIDE+(c&3)*8)=bst[i];}
 };
 auto decode_slice=[&](int stage){
  const int bank=(stage>>3)&1,ib=stage&7,il=tid&3;
#pragma unroll
  for(int i=0;i<2;i++){
   const int row=tid/4+i*64;
   if(ib==0){gd[i]=__builtin_bit_cast(half,raw[bank].d[row]);ud[i]=__builtin_bit_cast(half,raw[bank].d[128+row]);}
   auto decode=[&](int rr,half scale,uint16_t*dst){
    const int physical=(ib>>1)^((rr>>1)&3);
    const uint2 q=*(const uint2*)((const uint8_t*)raw[bank].qs+rr*64+physical*16+(ib&1)*8);
    const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255],signs=iq2_selector_sign[(q.y>>(7*il))&127];
    const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
    const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16),hi=uint32_t(q4x_f2bf(d*43.f));
    uint4 packet;packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
    *(uint4*)(dst+row*K256_LDS_STRIDE+il*8)=packet;
   };
   decode(row,gd[i],Ag);decode(128+row,ud[i],Au);
  }
 };
'''
restored=math.replace('K256_LDS_STRIDE','MMB_LDS_STRIDE').replace('K / 32','K / MMB_BK').replace('kk<32','kk<MMB_BK')
bootstrap='''    // One full original block primes bank0 before its first K32 decode.
    for(int slot=0;slot<4;slot++){raw_load(0,slot);raw_publish(0,slot);}
    __syncthreads();
    load_B(0);decode_slice(0);store_B();__syncthreads();'''
restored=restored.replace(bootstrap,'    load_regs(0); store_lds(); __syncthreads();')
prefetch='''        const int block=ks>>3,slot=ks&7;
        const bool copy_next=slot<4 && block+1<K/256;
        if(copy_next)raw_load(block+1,slot);
        if(ks+1<nks)load_B(ks+1);'''
restored=restored.replace(prefetch,'        if (ks + 1 < nks) load_regs(ks + 1);')
publish='''        // All old decoded consumers retired before either overwrite or bank flip.
        if(copy_next)raw_publish((block+1)&1,slot);
        if(ks+1<nks){decode_slice(ks+1);store_B();}'''
restored=restored.replace(publish,'        if (ks + 1 < nks) store_lds();')
assert restored==qualified[qualified.index('    v8f accg[TM][TN], accu[TM][TN];'):]

helper=preamble+math
wstart=b;wend=s.index('\n#include "',wstart);wrapper=s[wstart:wend].replace('selector_scale_reuse_gu','iq2_k256_lds_gu').replace('ds41_selector_scale_reuse_','ds41_iq2_k256_lds_')
wrapper=wrapper.replace('selector_scale_reuse_tile_gemm_glu<128,128,32,64,WT,true,true>','iq2_k256_lds_tile_glu').replace('128*MMB_LDS_STRIDE','128*40').replace('m0,cnt,ag,au,bs,limit);','m0,cnt,ag,au,bs,raw,limit);')
needle=' const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;';assert wrapper.count(needle)==1;wrapper=wrapper.replace(needle,' __shared__ __align__(16) Iq2K256RawBank raw[2];\n'+needle)
# Retain canonical and independentCPUexpanded reference, timer0cachedselector/timer1rawLDS.
h=h.replace('ds41_selector_scale_reuse_','PLACEHOLDER_RAW_').replace('ds41_selector_codebook_','ds41_selector_scale_reuse_').replace('PLACEHOLDER_RAW_','ds41_iq2_k256_lds_');h=h.replace('cached_scale_selector','rawK256_selector').replace('canonical/global/cachedscale IQ2','canonical/cachedscale/rawK256 IQ2')
(out/'fixture.inc').write_text(h);shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc');source=s[:wend]+'\n'+helper+'\n'+wrapper+'\n#include "'+str(out/'fixture.inc')+'"\n';source=source.replace(str(old/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(source);(out/'new-helper.cuh').write_text(helper+'\n'+wrapper)
plan={'SOURCE_ONLY':True,'build_executed':False,'GPU_executed':False,'compile':[v.replace(str(old),str(out)) for v in p['compile']],'link':[v.replace(str(old),str(out)) for v in p['link']],'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'qualified_baseline_plan':str(old/'plan.json'),'new_helper_sha256':sha(out/'new-helper.cuh'),'original_DSO_pins':p['DSO_hashes'],'math_reverse_projection_exact':True,'LDS_expected':64512,'barriers_staging_only_expected':322,'math_provenance':'exactqualifiedSHORT_A matrix/epilogue copied, ONLYstride40/K32loop and rawload/decode hooks differ; fullascendingK16 count5120WMMA/wave','host_protocol':'alloriginalvariable20scales CPU188mdecode/F32/BF16fullpoison/FP64/7immutables; timer0cachedselector vs1rawK256; noGPUauthorized','source_alignment':'fouru16->uint2 TWOper16Bchunk; no uint4GLOBALcast; uint4LDSdestinationaligned16','raw_banks':2,'decoded_A_A_B_banks':1,'independent_root_crosscheck':'M2304K5120 all46080blockqsstarts exactly12.5%16aligned;184320safe16Bchunks; bankpairuniquenessconfirmed','compile_gate_required':'naturalnoallocationclassregression/private0/spill0; actualrawcopy2b64/slot+maskedhalf andalignedDSstore; no preMMA halfpackingdrain;5120WMMAascending; exact64512LDS; noGPUbeforegate'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('SOURCE ONLY no compiler/GPU',out)
