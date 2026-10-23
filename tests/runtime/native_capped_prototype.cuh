#pragma once
// Experimental grid-stride wrapper: routed arithmetic copied verbatim except
// row tile scheduling; prepare only skips uniformly unused native work after
// writing pointer planes. No workspace changes. Not a production dispatch.
static int cap_tiles=64;static bool cap_skip=true;
namespace {
template<int Bits,bool Glu> __global__ void routed_capped(
    const std::uint64_t* wp,const std::uint64_t* up,
    const std::uint64_t* sp,const std::uint64_t* su,
    const unsigned short* x,const float* routing,unsigned short* output,
    int n,int k,int input_stride,float limit) {
    int expert=blockIdx.y,lane=threadIdx.x%32;
    if(!wp[expert])return;
    x+=std::size_t(expert)*input_stride;
    for(int tile=blockIdx.x;tile<(n+7)/8;tile+=gridDim.x){
    int base=(tile*4+threadIdx.x/32)*2;
    if(base>=n)continue;
    const auto* w=reinterpret_cast<const unsigned char*>(wp[expert]);
    const auto* s=Bits==4?reinterpret_cast<const unsigned char*>(sp[expert]):nullptr;
    const auto* wu=Glu?reinterpret_cast<const unsigned char*>(up[expert]):nullptr;
    const auto* ss=(Glu&&Bits==4)?reinterpret_cast<const unsigned char*>(su[expert]):nullptr;
    float sums[2][2]={{0,0},{0,0}};
    // Same lane-to-block assignment and per-lane flat fold as the reused
    // matvec. Across-lane summation differs from the old per32 scalar adapter.
    for(int g=lane;g<k/32;g+=32) {
        Block<Bits> w0(w,s,base,g,k),w1(w,s,base+1,g,k);
        if constexpr(Glu) {
            Block<Bits> u0(wu,ss,base,g,k),u1(wu,ss,base+1,g,k);
            #pragma unroll
            for(int j=0;j<32;++j){float a=f32(x[g*32+j]);
                sums[0][0]+=w0.value(j)*a;sums[1][0]+=w1.value(j)*a;
                sums[0][1]+=u0.value(j)*a;sums[1][1]+=u1.value(j)*a;}
        } else {
            #pragma unroll
            for(int j=0;j<32;++j){float a=f32(x[g*32+j]);
                sums[0][0]+=w0.value(j)*a;sums[1][0]+=w1.value(j)*a;}
        }
    }
    #pragma unroll
    for(int r=0;r<2;++r) {
        #pragma unroll
        for(int off=16;off;off/=2) {
            sums[r][0]+=__shfl_down(sums[r][0],off,32);
            if constexpr(Glu)sums[r][1]+=__shfl_down(sums[r][1],off,32);
        }
        if(lane==0) {
            float value=sums[r][0];
            if constexpr(Glu) {
                float gate=f32(bf16(value)),upvalue=f32(bf16(sums[r][1]));
                if(limit>0){gate=fminf(gate,limit);upvalue=fminf(fmaxf(upvalue,-limit),limit);}
                value=(gate/(1.0f+expf(-gate)))*upvalue*routing[expert];
            }
            output[std::size_t(expert)*n+base+r]=bf16(value);
        }
    }

    }
}
}
namespace ds41_fp4 {
static __global__ void prepare_q1_skip(const uint64_t * source_ptrs, const uint8_t * formats,
 const int32_t * ids, uint64_t * routed_ptrs, const float * input,
 unsigned short * quantized, int dim, int experts, int routes,bool skip) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 for(int item=index;item<6*routes;item+=gridDim.x*blockDim.x) {
   int projection=item/routes,slot=item%routes,expert=ids[slot];
   routed_ptrs[item]=(expert>=0&&expert<experts&&formats[expert]==4)
      ?source_ptrs[projection*experts+expert]:0;
 }
 if(skip){bool any=false;for(int slot=0;slot<routes;++slot){int e=ids[slot];any|=e>=0&&e<experts&&formats[e]==4;}if(!any)return;}
 if(index>=dim)return;
 float value=f32(bf16(input[index]));
 float maximum=fabsf(value);
 for(int off=16;off;off/=2)maximum=fmaxf(maximum,__shfl_xor(maximum,off,32));
 maximum=fmaxf(maximum,1e-4f);
 unsigned bits=__float_as_uint(maximum*(1.f/448.f));
 unsigned exponent=((bits>>23)&255)+((bits&0x7fffff)!=0);
 float scale=ds41::gpu::scale8(exponent);
 float restored=ds41::gpu::fp8(ds41::gpu::encode_fp8(value/scale))*scale;
 quantized[index]=bf16(restored);
}
inline hipError_t launch_fp4_capped(const uint64_t * source_ptrs,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 uint64_t * routed_ptrs,unsigned short * activation,unsigned short * hidden,
 unsigned short * quantized_hidden,unsigned short * projected,
 int dim,int inter,int routes,int experts,int64_t output_stride,float limit,
 hipStream_t stream) {
 if(!source_ptrs||!formats||!ids||!input||!routing||!output||!routed_ptrs||
 !activation||!hidden||!quantized_hidden||!projected||dim<128||dim>8192||dim%128||
 inter<128||inter>8192||inter%128||routes<1||routes>32||experts<1||
 output_stride<dim||!std::isfinite(limit)||limit<0)return hipErrorInvalidValue;
 prepare_q1_skip<<<(dim+127)/128,128,0,stream>>>(source_ptrs,formats,ids,routed_ptrs,input,activation,dim,experts,routes,cap_skip);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 if(cap_tiles){routed_capped<4,true><<<dim3(cap_tiles?std::min((inter+7)/8,cap_tiles):(inter+7)/8,routes),128,0,stream>>>(routed_ptrs,routed_ptrs+routes,
 routed_ptrs+3*routes,routed_ptrs+4*routes,activation,routing,hidden,inter,dim,0,limit);}else{routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(routed_ptrs,routed_ptrs+routes,
 routed_ptrs+3*routes,routed_ptrs+4*routes,activation,routing,hidden,inter,dim,0,limit);}
 error=hipGetLastError();if(error!=hipSuccess)return error;
 quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(hidden,quantized_hidden,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 if(cap_tiles){routed_capped<4,false><<<dim3(cap_tiles?std::min((dim+7)/8,cap_tiles):(dim+7)/8,routes),128,0,stream>>>(routed_ptrs+2*routes,nullptr,
 routed_ptrs+5*routes,nullptr,quantized_hidden,nullptr,projected,dim,inter,inter,0);}else{routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(routed_ptrs+2*routes,nullptr,
 routed_ptrs+5*routes,nullptr,quantized_hidden,nullptr,projected,dim,inter,inter,0);}
 error=hipGetLastError();if(error!=hipSuccess)return error;
 copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(projected,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
}
namespace ds41_mixed {
static __global__ void prepare_native_skip(const uint64_t * pointers,const uint8_t * formats,const int32_t * ids,uint64_t * gathered,const float * input,unsigned short * activation,int dim,int experts,int routes,bool skip) {
 int i=blockIdx.x*blockDim.x+threadIdx.x,slot=blockIdx.y;
 if(i<6) {int e=ids[slot];gathered[i*routes+slot]=(e>=0&&e<experts&&formats[e]==4)?pointers[i*experts+e]:0;}
 if(skip){int e=ids[slot];if(e<0||e>=experts||formats[e]!=4)return;}
 if(i>=dim)return;
 float value=f32(bf16(input[slot*dim+i])),maximum=fabsf(value);
 for(int off=16;off;off/=2)maximum=fmaxf(maximum,__shfl_xor(maximum,off,32));
 maximum=fmaxf(maximum,1e-4f);
 unsigned bits=__float_as_uint(maximum*(1.f/448.f));
 unsigned exponent=((bits>>23)&255)+((bits&0x7fffff)!=0);
 float scale=ds41::gpu::scale8(exponent);
 activation[slot*dim+i]=bf16(ds41::gpu::fp8(ds41::gpu::encode_fp8(value/scale))*scale);
}
inline hipError_t launch_capped(const uint64_t * pointers,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 Workspace w,int dim,int inter,int routes,int experts,int64_t output_stride,
 float limit,hipStream_t stream) {
 if(!pointers||!formats||!ids||!input||!routing||!output||!w.q8_input||!w.q8_hidden||
 !w.gate||!w.up||!w.hidden||!w.routed||!w.native_activation||!w.native_hidden||
 !w.native_quantized||!w.native_output||dim<256||dim>8192||dim%256||inter<256||
 inter>8192||inter%256||routes<1||routes>32||experts<1||output_stride<dim||
 !std::isfinite(limit)||limit<=0)return hipErrorInvalidValue;
 initialize_output<<<(routes*dim+255)/256,256,0,stream>>>(output,formats,ids,dim,routes,experts,output_stride);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 // Quantize shared input ONCE, then reuse existing library dot products twice.
 ds41_iq1::quantize_rows<<<dim3((dim+127)/128,routes),128,0,stream>>>(input,static_cast<block_q8_1*>(w.q8_input),dim,routes,dim);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 compact_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,routes,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 prepare_native_skip<<<dim3((dim+127)/128,routes),128,0,stream>>>(pointers,formats,ids,w.routed,input,w.native_activation,dim,experts,routes,cap_skip);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 if(cap_tiles){routed_capped<4,true><<<dim3(cap_tiles?std::min((inter+7)/8,cap_tiles):(inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);}else{routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);}
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(w.native_hidden,w.native_quantized,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 if(cap_tiles){routed_capped<4,false><<<dim3(cap_tiles?std::min((dim+7)/8,cap_tiles):(dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);}else{routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);}
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(w.native_output,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
inline hipError_t launch_q1_capped(const uint64_t * pointers,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 Workspace w,int dim,int inter,int routes,int experts,int64_t output_stride,
 float limit,hipStream_t stream) {
 if(!pointers||!formats||!ids||!input||!routing||!output||!w.q8_input||!w.q8_hidden||
 !w.gate||!w.up||!w.hidden||!w.routed||!w.native_activation||!w.native_hidden||
 !w.native_quantized||!w.native_output||dim<256||dim>8192||dim%256||inter<256||
 inter>8192||inter%256||routes<1||routes>32||experts<1||output_stride<dim||
 !std::isfinite(limit)||limit<=0)return hipErrorInvalidValue;
 initialize_output<<<(routes*dim+255)/256,256,0,stream>>>(output,formats,ids,dim,routes,experts,output_stride);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 // Quantize shared input ONCE, then reuse existing library dot products twice.
 ds41_iq1::quantize_rows<<<(dim+127)/128,128,0,stream>>>(input,static_cast<block_q8_1*>(w.q8_input),dim,1,dim);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 compact_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,1,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 return ds41_fp4::launch_fp4_capped(pointers,formats,ids,input,routing,output,w.routed,
 w.native_activation,w.native_hidden,w.native_quantized,w.native_output,
 dim,inter,routes,experts,output_stride,limit,stream);
}
}

namespace ds41_mixed {
inline hipError_t stage_base(const uint64_t * pointers,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 Workspace w,int dim,int inter,int routes,int experts,int64_t output_stride,
 float limit,hipStream_t stream) { prepare_native<<<dim3((dim+127)/128,routes),128,0,stream>>>(pointers,formats,ids,w.routed,input,w.native_activation,dim,experts,routes);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(w.native_hidden,w.native_quantized,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(w.native_output,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
}

namespace ds41_mixed {
inline hipError_t stage_candidate(const uint64_t * pointers,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 Workspace w,int dim,int inter,int routes,int experts,int64_t output_stride,
 float limit,hipStream_t stream) { prepare_native_skip<<<dim3((dim+127)/128,routes),128,0,stream>>>(pointers,formats,ids,w.routed,input,w.native_activation,dim,experts,routes,cap_skip);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 if(cap_tiles){routed_capped<4,true><<<dim3(cap_tiles?std::min((inter+7)/8,cap_tiles):(inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);}else{routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);}
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(w.native_hidden,w.native_quantized,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 if(cap_tiles){routed_capped<4,false><<<dim3(cap_tiles?std::min((dim+7)/8,cap_tiles):(dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);}else{routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);}
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(w.native_output,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
}
