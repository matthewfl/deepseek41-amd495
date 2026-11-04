// Bench-only: generated maintained WMMA and RoPE primitives precede this file.
// No runtime dispatch or production allocation changes.
namespace two_pass {
constexpr int D=512,H=64,S=640,LD=520;
using itile=tile<16,8,half2,get_input_data_layout()>;
using atile=tile<16,16,float,DATA_LAYOUT_J_MAJOR>;
__device__ int selected_row(int token,int ordinal,const int*b,const int*ids,const int*counts){
 const int *v=b+4*token;int raw=max(0,v[1]-v[0]+1);
 if(ordinal<raw)return v[0]+ordinal;
 return ordinal<raw+counts[token]?ids[size_t(token)*512+ordinal-raw]:-1;
}
// Exact maintained F32 rotation then F16 boundary, once per input element.
__global__ void pack_q(half*out,const float*q,int tokens,const float*coeff,bool rope){
 size_t pair=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(pair>=size_t(tokens)*H*D/2)return;
 size_t i=pair*2;int dim=i%D,token=(i/D)%tokens;float a=q[i],b=q[i+1];
 if(rope&&dim>=448){size_t j=size_t(token)*64+dim-448;ds4_apply_inverse_rope_pair(a,b,coeff[j],coeff[j+1],a,b);}
 reinterpret_cast<half2*>(out)[pair]=__floats2half2_rn(a,b);
}
// Each wave computes all512 dimensions for16heads: no cross-wave score sum.
template<bool PACKED=false>
__global__ void qk(float*scores,const float*q,const half*kv,const int*b,const int*ids,
 const int*counts,int tokens,int nkv,float scale,const float*coeff,bool rope,const half*packed=nullptr){
 const int token=blockIdx.y,base=blockIdx.x*16,tid=threadIdx.y*32+threadIdx.x,wave=threadIdx.y;
 __shared__ __align__(16) half keys[16*LD];
 for(int i=tid;i<16*D;i+=128){int r=selected_row(token,base+i/D,b,ids,counts);
  keys[(i/D)*LD+i%D]=(r>=0&&r<nkv)?kv[size_t(r)*D+i%D]:half{};
 }
 __syncthreads();
 atile acc;
 // Deliberately stream Q fragments rather than keeping32tiles resident.
#pragma unroll 1
 for(int slice=0;slice<32;++slice){
  itile k,query;load_generic(k,reinterpret_cast<const half2*>(keys)+slice*8,LD/2);
#pragma unroll
  for(int e=0;e<itile::ne;++e){int head=wave*16+itile::get_i(e),dim=slice*16+2*itile::get_j(e);
   if constexpr(PACKED){query.x[e]=reinterpret_cast<const half2*>(packed+size_t(head)*tokens*D+size_t(token)*D)[dim/2];}
   else {
    const float*qh=q+size_t(head)*tokens*D+size_t(token)*D;float a=qh[dim],c=qh[dim+1];
    if(rope&&dim>=448){size_t j=size_t(token)*64+dim-448;ds4_apply_inverse_rope_pair(a,c,coeff[j],coeff[j+1],a,c);}
    query.x[e]=__floats2half2_rn(a,c);
   }
  }
  mma(acc,k,query);
 }
#pragma unroll
 for(int e=0;e<atile::ne;++e){int key=base+atile::get_i(e),head=wave*16+atile::get_j(e);
  int r=selected_row(token,key,b,ids,counts);
  scores[(size_t(token)*H+head)*S+key]=(r>=0&&r<nkv)?acc.x[e]*scale:-INFINITY;
 }
}
// Stable full-row max includes sink. Exponentials remain F16, denominator F32.
// This changes online summation order, so numerical equality is not asserted.
__global__ void softmax(half*p,float*denom,const float*scores,const float*sinks){
 const size_t row=blockIdx.x;const int tid=threadIdx.x;float mx=sinks[row%H];
 for(int k=tid;k<S;k+=256)mx=fmaxf(mx,scores[row*S+k]);
 for(int d=16;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
 __shared__ float buf[8];if(tid%32==0)buf[tid/32]=mx;__syncthreads();
 mx=buf[tid%8];for(int d=4;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
 __syncthreads(); // All waves must finish reading max scratch before sum reuses it.
 float sum=0;
 for(int k=tid;k<S;k+=256){float v=__expf(scores[row*S+k]-mx);p[row*S+k]=__float2half_rn(v);sum+=v;}
 for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
 if(tid%32==0)buf[tid/32]=sum;__syncthreads();
 if(tid==0){float total=__expf(sinks[row%H]-mx);for(int w=0;w<8;++w)total+=buf[w];denom[row]=total;}
}
// One CTA/query, all64heads, reuses each staged KV tile across four groups.
__global__ void pv(float*out,const half*p,const float*denom,const half*kv,const int*b,
 const int*ids,const int*counts,int nkv,const float*coeff,bool rope){
 const int token=blockIdx.x,tid=threadIdx.y*32+threadIdx.x,wave=threadIdx.y;
 __shared__ __align__(16) half keys[16*LD];
 __shared__ __align__(16) half weights[H*16];
 atile acc[4][2];
 for(int base=0;base<S;base+=16){
  for(int i=tid;i<16*D;i+=512){int r=selected_row(token,base+i/D,b,ids,counts);
   keys[(i/D)*LD+i%D]=(r>=0&&r<nkv)?kv[size_t(r)*D+i%D]:half{};
  }
  for(int i=tid;i<H*16;i+=512)weights[i]=p[(size_t(token)*H+i/16)*S+base+i%16];
  __syncthreads();
#pragma unroll
  for(int g=0;g<4;++g){itile wt;load_generic(wt,reinterpret_cast<const half2*>(weights+g*256),8);
#pragma unroll
   for(int s=0;s<2;++s){itile value;int db=wave*32+s*16;
#pragma unroll
    for(int e=0;e<itile::ne;++e){int dim=db+itile::get_i(e),kp=itile::get_j(e);
     value.x[e]=__halves2half2(keys[2*kp*LD+dim],keys[(2*kp+1)*LD+dim]);}
    mma(acc[g][s],wt,value);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int g=0;g<4;++g){
#pragma unroll
  for(int s=0;s<2;++s){
#pragma unroll
   for(int e=0;e<atile::ne;++e){int head=g*16+atile::get_i(e),dim=wave*32+s*16+atile::get_j(e);
    float v=acc[g][s].x[e]/denom[size_t(token)*H+head];
    if(rope&&dim>=448){float partner=__shfl_xor_sync(0xffffffffu,v,1);float a=(dim&1)?partner:v,c=(dim&1)?v:partner;
     size_t j=size_t(token)*64+(dim-448)/2*2;float y0,y1;ds4_apply_inverse_rope_pair(a,c,coeff[j],coeff[j+1],y0,y1);v=(dim&1)?y1:y0;}
    out[(size_t(token)*H+head)*D+dim]=v;
   }
  }
 }
}
}
