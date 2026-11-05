// Private lossless BF16 magnitude-table packet; same IQ2 weights/hidden edge.
struct alignas(16) NibbleBlock {uint32_t codes[32];uint2 table[8];};
static_assert(sizeof(NibbleBlock)==192);
__device__ __forceinline__ uint2 nibble_magnitude_table(float d){
 return make_uint2(uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16),uint32_t(q4x_f2bf(d*43.f)));
}
__device__ __forceinline__ uint32_t nibble_code8(uint64_t grid,uint8_t signs){
 uint32_t q=0;
#pragma unroll
 for(int j=0;j<8;j++){unsigned v=(grid>>(j*8))&255;unsigned code=(v==8?0:v==25?1:2)|(((signs>>j)&1)<<2);q|=code<<(j*4);}return q;
}
__device__ __forceinline__ void nibble_store8(uint32_t q,uint2 table,uint16_t*out){
#pragma unroll
 for(int j=0;j<4;j++){
  const uint32_t pair=q>>(8*j),lo=2*(pair&3),hi=2*((pair>>4)&3);
  const uint32_t selectors=lo|((lo+1)<<8)|(hi<<16)|((hi+1)<<24);
  const uint32_t packed=__builtin_amdgcn_perm(table.y,table.x,selectors);
  const uint32_t signs=((pair&4)<<13)|((pair&64)<<25);
  *reinterpret_cast<uint32_t*>(out+2*j)=packed^signs;
 }
}
__global__ void nibble_descriptors(const int*bounds,const uint32_t*big,int n,int*map,int*hot,uint32_t*hd,uint32_t*fd,unsigned*errors){
 int e=threadIdx.x+blockIdx.x*blockDim.x;
 if(e<384){int slot=0;for(int i=0;i<e;i++)slot+=bounds[i+1]-bounds[i]>=256;bool yes=bounds[e+1]-bounds[e]>=256;map[e]=yes?slot:-1;if(yes){if(slot>=48)atomicAdd(errors,1u);else hot[slot]=e;}if(e==383&&slot+int(yes)!=48)atomicAdd(errors,1u);}
 for(int i=e;i<n;i+=gridDim.x*blockDim.x){uint32_t d=big[i];bool yes=bounds[(d&65535)+1]-bounds[d&65535]>=256;hd[i]=yes?d:UINT32_MAX;fd[i]=yes?UINT32_MAX:d;}
}
__global__ void nibble_pack(const uint8_t*g,const uint8_t*u,size_t eb,NibbleBlock*out,const int*hot){
 constexpr size_t NB=size_t(48)*2*2304*20;
 size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(p>=NB*8)return;int group=p%8;size_t b=p/8;int kb=b%20,row=b/20%2304,role=b/(20*2304)%2,slot=b/(20*2304*2),e=hot[slot];
 const auto*src=reinterpret_cast<const block_iq2_xxs*>((role?u:g)+size_t(e)*eb+size_t(row)*1320)+kb;
 const uint16_t*q=src->qs+4*group;uint32_t codes=uint32_t(q[0])|uint32_t(q[1])<<16,aux=uint32_t(q[2])|uint32_t(q[3])<<16;
 const float d=float(src->d)*(0.5f+(aux>>28))*0.25f;
 out[b].table[group]=nibble_magnitude_table(d);
#pragma unroll
 for(int il=0;il<4;il++)out[b].codes[group*4+il]=nibble_code8(iq2xxs_grid[(codes>>(8*il))&255],ksigns_iq2xs[(aux>>(7*il))&127]);
}
__global__ void nibble_decode_oracle(const NibbleBlock*packed,uint16_t*out,size_t blocks){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=blocks*32)return;const uint2 table=packed[i/32].table[(i%32)/4];nibble_store8(packed[i/32].codes[i%32],table,out+i*8);}
// All 64 pairs including padding slots. Host oracle directly selects 16-bit words.
__global__ void nibble_perm_oracle(uint32_t*out){unsigned i=threadIdx.x;if(i>=64)return;alignas(4) uint16_t values[8];uint32_t code=(i&7)|((i>>3&7)<<4);nibble_store8(code,make_uint2(0x12340080u,0x00003f80u),values);out[i]=uint32_t(values[0])|uint32_t(values[1])<<16;}
struct NibbleSynthetic {uint32_t code;uint2 table;};
__global__ void nibble_synthetic_oracle(const NibbleSynthetic*in,uint16_t*out,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){const uint2 table=in[i].table;nibble_store8(in[i].code,table,out+i*8);}}
