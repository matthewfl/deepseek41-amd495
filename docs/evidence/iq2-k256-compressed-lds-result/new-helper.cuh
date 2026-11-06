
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
    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { accg[i][j][e] = 0.f; accu[i][j][e] = 0.f; }
    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;
    const int nks = K / 32;
    // One full original block primes bank0 before its first K32 decode.
    for(int slot=0;slot<4;slot++){raw_load(0,slot);raw_publish(0,slot);}
    __syncthreads();
    load_B(0);decode_slice(0);store_B();__syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        const int block=ks>>3,slot=ks&7;
        const bool copy_next=slot<4 && block+1<K/256;
        if(copy_next)raw_load(block+1,slot);
        if(ks+1<nks)load_B(ks+1);
#if defined(DS41_MMB_PAIRED_K16_LOOP)
        auto mma_step=[&](const int kk){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*K256_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*K256_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * K256_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * K256_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        };
        if constexpr(DS4 && BM==128){
#pragma unroll 1
            for(int kk=0;kk<32;kk+=16)mma_step(kk);
        } else {
#pragma unroll
            for(int kk=0;kk<32;kk+=16)mma_step(kk);
        }
#else
#pragma unroll
        for(int kk=0;kk<32;kk+=16){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*K256_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*K256_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * K256_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * K256_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        }
#endif
        __syncthreads();
        // All old decoded consumers retired before either overwrite or bank flip.
        if(copy_next)raw_publish((block+1)&1,slot);
        if(ks+1<nks){decode_slice(ks+1);store_B();}
        __syncthreads();
    }
    float * stg = (float *)((BN * K256_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : Ag) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if constexpr (WTYPE == -4) {
                        const float g = __uint_as_float(unsigned(q4x_f2bf(accg[i][j][e])) << 16);
                        const float u = __uint_as_float(unsigned(q4x_f2bf(accu[i][j][e])) << 16);
                        const int row = drow(wn * WTN + j * 16 + 2 * e + (lane >> 4));
                        const float gate = fminf(g, limit);
                        const float up = fminf(fmaxf(u, -limit), limit);
                        v[e] = row < 0 ? 0.f : (gate / (1.f + expf(-gate))) * up * native_routing[row];
                    } else if constexpr (DS4) {
                        v[e] = ggml_cuda_op_swiglu_ds4_single(accg[i][j][e], accu[i][j][e], limit);
                    } else {
                        v[e] = ggml_cuda_op_silu_single(accg[i][j][e]) * accu[i][j][e];
                    }
                }
                mmb_store_tile(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            } else { __syncthreads(); __syncthreads(); }
        }
    }
}




__global__ void __launch_bounds__(256,1) iq2_k256_lds_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,uint16_t*hidden,bool store_f32,
 const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t ag[128*40],au[128*40],bs[128*40];
 __shared__ __align__(16) Iq2K256RawBank raw[2];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 iq2_k256_lds_tile_glu(g+size_t(e)*expert_bytes+size_t(m0)*rowbytes,u+size_t(e)*expert_bytes+size_t(m0)*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,hidden,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,raw,limit);
}
const void *ds41_iq2_k256_lds_function(){return (const void*)iq2_k256_lds_gu;}
hipError_t ds41_iq2_k256_lds_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 iq2_k256_lds_gu<<<dim3((M+127)/128,descriptors),256>>>(g,u,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}
