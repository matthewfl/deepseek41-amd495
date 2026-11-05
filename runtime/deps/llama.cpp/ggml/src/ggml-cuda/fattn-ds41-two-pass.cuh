#pragma once
// Exact qualified bench policy, now driven by the existing DS4 operator.
namespace ds4_prefill_two_pass {
using namespace ggml_cuda_mma;
constexpr int D=512,H=64,S=640,LD=520,TILE_LD=72;
using itile=tile<16,8,half2,get_input_data_layout()>;
using atile=tile<16,16,float,DATA_LAYOUT_J_MAJOR>;
__device__ int selected_row(int token,int ordinal,const int*b,const int*ids,const int*counts){
 const int *v=b+4*token;int raw=max(0,v[1]-v[0]+1);
 if(ordinal<raw)return v[0]+ordinal;
 return ordinal<raw+counts[token]?ids[size_t(token)*512+ordinal-raw]:-1;
}
__global__ void pack_q(half*out,const float*q,int tokens,const float*coeff,bool rope,size_t q_stride_token,size_t q_stride_head){
 size_t pair=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(pair>=size_t(tokens)*H*D/2)return;
 size_t i=pair*2;int dim=i%D,token=(i/D)%tokens,head=i/(size_t(tokens)*D);
 const float*input=q+size_t(head)*q_stride_head+size_t(token)*q_stride_token+dim;float a=input[0],b=input[1];
 if(rope&&dim>=448){size_t j=size_t(token)*64+dim-448;ds4_apply_inverse_rope_pair(a,b,coeff[j],coeff[j+1],a,b);}
 reinterpret_cast<half2*>(out)[pair]=__floats2half2_rn(a,b);
}
__global__ void softmax(half*p,float*denom,const float*scores,const float*sinks){
 const size_t row=blockIdx.x;const int tid=threadIdx.x;float mx=sinks?sinks[row%H]:-INFINITY;
 for(int k=tid;k<S;k+=256)mx=fmaxf(mx,scores[row*S+k]);
 for(int d=16;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
 __shared__ float buf[8];if(tid%32==0)buf[tid/32]=mx;__syncthreads();
 mx=buf[tid%8];for(int d=4;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
 __syncthreads(); // All waves must finish reading max scratch before sum reuses it.
 float sum=0;
 for(int k=tid;k<S;k+=256){float v=__expf(scores[row*S+k]-mx);p[row*S+k]=__float2half_rn(v);sum+=v;}
 for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
 if(tid%32==0)buf[tid/32]=sum;__syncthreads();
 if(tid==0){float total=sinks?__expf(sinks[row%H]-mx):0.0f;for(int w=0;w<8;++w)total+=buf[w];denom[row]=total;}
}
__global__ void qk_tiled(float*scores,const half*packed,const half*kv,const int*b,
 const int*ids,const int*counts,int tokens,int nkv,float scale){
 const int token=blockIdx.y,base=blockIdx.x*64,tid=threadIdx.y*32+threadIdx.x;
 const int hm=(threadIdx.y/2)*32,kn=(threadIdx.y%2)*32;
 __shared__ __align__(16) half query[64*TILE_LD],keys[64*TILE_LD];
 atile acc[2][2];
 for(int slice=0;slice<D;slice+=64){
  // Eight adjacent F16 dimensions/packet. D512, slice64 and LDS72
  // give16B alignment; no packet crosses a row or K-stage boundary.
  for(int packet=tid;packet<64*8;packet+=128){int row=packet/8,d=(packet%8)*8;
   *reinterpret_cast<uint4*>(query+row*TILE_LD+d)=
    *reinterpret_cast<const uint4*>(packed+(size_t(row)*tokens+token)*D+slice+d);
   int r=selected_row(token,base+row,b,ids,counts);
   const uint4 value=(r>=0&&r<nkv)?*reinterpret_cast<const uint4*>(kv+size_t(r)*D+slice+d):uint4{};
   *reinterpret_cast<uint4*>(keys+row*TILE_LD+d)=value;
  }
  __syncthreads();
  #pragma unroll
  for(int kk=0;kk<64;kk+=16){itile q[2],k[2];
   #pragma unroll
   for(int i=0;i<2;i++)load_generic(q[i],reinterpret_cast<const half2*>(query+(hm+i*16)*TILE_LD+kk),TILE_LD/2);
   #pragma unroll
   for(int j=0;j<2;j++)load_generic(k[j],reinterpret_cast<const half2*>(keys+(kn+j*16)*TILE_LD+kk),TILE_LD/2);
   #pragma unroll
   for(int i=0;i<2;i++){
    #pragma unroll
    for(int j=0;j<2;j++)mma(acc[i][j],k[j],q[i]);
   }
  }
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<2;i++){
  #pragma unroll
  for(int j=0;j<2;j++){
   #pragma unroll
   for(int e=0;e<atile::ne;e++){
    int key=base+kn+j*16+atile::get_i(e),head=hm+i*16+atile::get_j(e);
    int r=selected_row(token,key,b,ids,counts);
    scores[(size_t(token)*H+head)*S+key]=(r>=0&&r<nkv)?acc[i][j].x[e]*scale:-INFINITY;
   }
  }
 }
}
__global__ void pv_tiled(float*out,const half*p,const float*denom,const half*kv,const int*b,
 const int*ids,const int*counts,int nkv,const float*coeff,bool rope){
 const int token=blockIdx.y,dim0=blockIdx.x*64,tid=threadIdx.y*32+threadIdx.x;
 const int hm=(threadIdx.y/2)*32,dn=(threadIdx.y%2)*32;
 __shared__ __align__(16) half weights[64*TILE_LD],values[64*TILE_LD];
 atile acc[2][2];
 for(int base=0;base<S;base+=64){
  for(int packet=tid;packet<64*8;packet+=128){int row=packet/8,k=(packet%8)*8;
   *reinterpret_cast<uint4*>(weights+row*TILE_LD+k)=
    *reinterpret_cast<const uint4*>(p+(size_t(token)*H+row)*S+base+k);
   const int key=packet/8,dim=(packet%8)*8,r=selected_row(token,base+key,b,ids,counts);
   // KV is key-major globally; PV needs dimension-major LDS. Load one
   // coalesced16B packet then explicitly transpose its eight halfwords.
   union Packet {uint4 packed;uint16_t h[8];} value;
   value.packed=(r>=0&&r<nkv)?*reinterpret_cast<const uint4*>(kv+size_t(r)*D+dim0+dim):uint4{};
   #pragma unroll
   for(int j=0;j<8;j++)reinterpret_cast<uint16_t*>(values)[(dim+j)*TILE_LD+key]=value.h[j];
  }
  __syncthreads();
  #pragma unroll
  for(int kk=0;kk<64;kk+=16){itile wt[2],v[2];
   #pragma unroll
   for(int i=0;i<2;i++)load_generic(wt[i],reinterpret_cast<const half2*>(weights+(hm+i*16)*TILE_LD+kk),TILE_LD/2);
   #pragma unroll
   for(int j=0;j<2;j++)load_generic(v[j],reinterpret_cast<const half2*>(values+(dn+j*16)*TILE_LD+kk),TILE_LD/2);
   #pragma unroll
   for(int i=0;i<2;i++){
    #pragma unroll
    for(int j=0;j<2;j++)mma(acc[i][j],wt[i],v[j]);
   }
  }
  __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<2;i++){
  #pragma unroll
  for(int j=0;j<2;j++){
   #pragma unroll
   for(int e=0;e<atile::ne;e++){
    int head=hm+i*16+atile::get_i(e),dim=dim0+dn+j*16+atile::get_j(e);
    float v=acc[i][j].x[e]/denom[size_t(token)*H+head];
    if(rope&&dim>=448){float partner=__shfl_xor_sync(0xffffffffu,v,1);float a=(dim&1)?partner:v,c=(dim&1)?v:partner;
     size_t z=size_t(token)*64+(dim-448)/2*2;float y0,y1;ds4_apply_inverse_rope_pair(a,c,coeff[z],coeff[z+1],y0,y1);v=(dim&1)?y1:y0;}
    out[(size_t(token)*H+head)*D+dim]=v;
   }
  }
 }
}
}
