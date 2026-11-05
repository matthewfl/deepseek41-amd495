// Private benchmark representation. Original IQ2 values; no new quantizer.
struct alignas(16) NibbleBlock { uint32_t codes[32]; float scale[8]; };
static_assert(sizeof(NibbleBlock)==160);
__device__ __forceinline__ uint32_t nibble_code8(uint64_t grid,uint8_t signs){
 uint32_t q=0;
#pragma unroll
 for(int j=0;j<8;j++){unsigned v=(grid>>(j*8))&255;unsigned code=(v==8?0:v==25?1:2)|(((signs>>j)&1)<<2);q|=code<<(j*4);}return q;
}
__device__ __forceinline__ void nibble_store8(uint32_t q,float d,uint16_t*out){
 const uint32_t even=__builtin_amdgcn_perm(0x00d5e7f8u,0x002b1908u,q&0x07070707u);
 const uint32_t odd=__builtin_amdgcn_perm(0x00d5e7f8u,0x002b1908u,(q>>4)&0x07070707u);
#pragma unroll
 for(int j=0;j<4;j++){
  // Integer sign extension is explicit; do not unsigned-convert negative bytes.
  out[j*2]=q4x_f2bf(d*float(int(int8_t(even>>(8*j)))));
  out[j*2+1]=q4x_f2bf(d*float(int(int8_t(odd>>(8*j)))));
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
 out[b].scale[group]=float(src->d)*(0.5f+(aux>>28))*0.25f;
#pragma unroll
 for(int il=0;il<4;il++)out[b].codes[group*4+il]=nibble_code8(iq2xxs_grid[(codes>>(8*il))&255],ksigns_iq2xs[(aux>>(7*il))&127]);
}
__global__ void nibble_decode_oracle(const NibbleBlock*packed,uint16_t*out,size_t blocks){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=blocks*32)return;nibble_store8(packed[i/32].codes[i%32],packed[i/32].scale[(i%32)/4],out+i*8);}
__global__ void nibble_perm_oracle(uint32_t*out){unsigned i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=4096)return;uint32_t q=(i&7)|((i>>3&7)<<8)|((i>>6&7)<<16)|((i>>9&7)<<24);out[i]=__builtin_amdgcn_perm(0x00d5e7f8u,0x002b1908u,q);}

struct NibbleSynthetic {uint32_t code;float scale;};
__global__ void nibble_synthetic_oracle(const NibbleSynthetic*in,uint16_t*out,size_t n){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)nibble_store8(in[i].code,in[i].scale,out+i*8);}
