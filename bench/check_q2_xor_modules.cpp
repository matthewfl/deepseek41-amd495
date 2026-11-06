// Host-only fixed Q2 down control. No GPU kernel compilation.
#include <hip/hip_runtime_api.h>
#include "ggml.h"
#include "ggml-quants.h"
#include <cblas.h>
extern "C" void openblas_set_num_threads(int);
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
#include <functional>
#define CK(x) do{auto s=(x);if(s!=hipSuccess)throw std::runtime_error(hipGetErrorString(s));}while(0)
static void need(bool x,const char*m){if(!x)throw std::runtime_error(m);}
struct Allocation{void*p=nullptr;size_t bytes;explicit Allocation(size_t n):bytes(n){CK(hipMalloc(&p,n));}~Allocation(){hipFree(p);}Allocation(const Allocation&)=delete;};
static uint64_t hash(const void*p,size_t n){auto*b=(const unsigned char*)p;uint64_t h=14695981039346656037ull;while(n--){h^=*b++;h*=1099511628211ull;}return h;}
int main(int argc,char**argv)try{
 setvbuf(stdout,nullptr,_IONBF,0);need(argc==5,"q128|341 baselineELF candidateELF numerical|timing");const int Q=atoi(argv[1]);need(Q==128||Q==341,"fixed route sizes");const bool timing=!strcmp(argv[4],"timing");need(timing||!strcmp(argv[4],"numerical"),"explicit mode");
 constexpr int E=8,M=5120,K=2304;const int rows=E*Q;const size_t count=size_t(rows)*M,rowbytes=ggml_row_size(GGML_TYPE_Q2_K,K),eb=M*rowbytes;
 hipModule_t modules[2];CK(hipModuleLoad(&modules[0],argv[2]));CK(hipModuleLoad(&modules[1],argv[3]));hipFunction_t fn[2];
 const char*names[]={"_ZN12_GLOBAL__N_117mmb_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0EEEvPKhPKPKvmPKtPfPtbPKiSC_SC_PKjiiS2_","_ZN12_GLOBAL__N_120q2_xor_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0EEEvPKhPKPKvmPKtPfPtbPKiSC_SC_PKjiiS2_"};
 for(int i=0;i<2;++i){CK(hipModuleGetFunction(&fn[i],modules[i],names[i]));printf("MODULE arm%d function%s\n",i,names[i]);}
 // All source data/pointer tables are identical in both arms. Q2 includes affine minima.
 std::mt19937 rng(495);std::vector<unsigned char>quant(eb*E);for(auto&v:quant)v=uint8_t(rng());
 for(int e=0;e<E;++e)for(int m=0;m<M;++m)for(int kb=0;kb<K/256;++kb){auto*b=reinterpret_cast<block_q2_K*>(quant.data()+size_t(e)*eb+size_t(m)*rowbytes)+kb;b->d=ggml_fp32_to_fp16(.0004f+.000003f*(kb+e+2*(m%17)));b->dmin=ggml_fp32_to_fp16(.00012f+.000001f*(2*kb+e+(m%11)));}
 std::vector<ggml_bf16_t>input(size_t(rows)*K);std::uniform_real_distribution<float>rnd(-.1f,.1f);for(auto&v:input)v=ggml_fp32_to_bf16(rnd(rng));
 std::vector<int32_t>permutation(rows);for(int i=0;i<rows;++i)permutation[i]=i;std::shuffle(permutation.begin(),permutation.end(),rng);std::vector<int32_t>bounds(E+1);for(int e=0;e<=E;++e)bounds[e]=e*Q;std::vector<uint32_t>desc{UINT32_MAX};for(int e=0;e<E;++e)for(int tile=0;tile<(Q+127)/128;++tile)desc.push_back(e|(tile<<16));desc.push_back(UINT32_MAX);std::vector<uint8_t>formats(E,16);
 Allocation weights(quant.size()),activation(input.size()*2),ids(permutation.size()*4),bd(bounds.size()*4),ds(desc.size()*4),fmt(E),ptr(E*8);CK(hipMemcpy(weights.p,quant.data(),quant.size(),hipMemcpyHostToDevice));CK(hipMemcpy(activation.p,input.data(),input.size()*2,hipMemcpyHostToDevice));CK(hipMemcpy(ids.p,permutation.data(),permutation.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(bd.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(ds.p,desc.data(),desc.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(fmt.p,formats.data(),E,hipMemcpyHostToDevice));std::vector<const void*>pointers(E);for(int e=0;e<E;++e)pointers[e]=(const uint8_t*)weights.p+size_t(e)*eb;CK(hipMemcpy(ptr.p,pointers.data(),E*8,hipMemcpyHostToDevice));
 Allocation out0((count+64)*4),out1((count+64)*4);std::array<Allocation*,2>outs{&out0,&out1};constexpr uint32_t guard=0x13579bdf;
 auto poison=[&](){for(auto*o:outs){CK(hipMemset(o->p,0xff,o->bytes));std::array<uint32_t,32>g;g.fill(guard);CK(hipMemcpy(o->p,g.data(),128,hipMemcpyHostToDevice));CK(hipMemcpy((char*)o->p+(count+32)*4,g.data(),128,hipMemcpyHostToDevice));}};
 auto launch=[&](int arm){const uint8_t*W=nullptr;const void*const*table=(const void*const*)ptr.p;size_t bytes=eb;const uint16_t*X=(const uint16_t*)activation.p;float*D=(float*)outs[arm]->p+32;uint16_t*Dh=nullptr;bool store_f32=true;const int32_t*src=(int32_t*)ids.p,*dst=src,*bounds_ptr=(int32_t*)bd.p;const uint32_t*des=(uint32_t*)ds.p;int m=M,k=K;const uint8_t*f=(uint8_t*)fmt.p;void*args[]={&W,&table,&bytes,&X,&D,&Dh,&store_f32,&src,&dst,&bounds_ptr,&des,&m,&k,&f};CK(hipModuleLaunchKernel(fn[arm],M/128,desc.size(),1,256,1,1,0,nullptr,args,nullptr));};
 auto get=[&](int arm){std::vector<uint32_t>g(count+64);CK(hipMemcpy(g.data(),outs[arm]->p,g.size()*4,hipMemcpyDeviceToHost));for(size_t i=0;i<32;++i)need(g[i]==guard&&g[count+32+i]==guard,"output guard overwritten");std::vector<float>v(count);memcpy(v.data(),g.data()+32,count*4);for(float x:v)need(std::isfinite(x),"output unwritten/nonfinite");return v;};
 // Canonical independent CPU decode then BF16 rounding, followed by existing CPU BLAS.
 // No device-side predecode/reference kernel or new quantization is introduced.
 openblas_set_num_threads(16);std::vector<float>reference(count),decoded(size_t(M)*K),gathered(size_t(Q)*K),cpu(size_t(Q)*M),row(K);std::vector<float>spot_weights;double spot_error[2]={},spot_norm=0;std::vector<std::array<int,3>>spots;for(int i=0;i<63;++i)spots.push_back({i%E,(i*37)%Q,(i*71)%M});spots.push_back({E-1,Q-1,M-1});std::vector<double>fp64(spots.size());
 for(int e=0;e<E;++e){for(int m=0;m<M;++m){dequantize_row_q2_K(reinterpret_cast<const block_q2_K*>(quant.data()+size_t(e)*eb+size_t(m)*rowbytes),row.data(),K);for(int k=0;k<K;++k)decoded[size_t(m)*K+k]=ggml_bf16_to_fp32(ggml_fp32_to_bf16(row[k]));}for(int q=0;q<Q;++q)for(int k=0;k<K;++k)gathered[size_t(q)*K+k]=ggml_bf16_to_fp32(input[size_t(permutation[e*Q+q])*K+k]);cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,Q,M,K,1,gathered.data(),K,decoded.data(),K,0,cpu.data(),M);for(int q=0;q<Q;++q)memcpy(reference.data()+size_t(permutation[e*Q+q])*M,cpu.data()+size_t(q)*M,M*4);for(size_t n=0;n<spots.size();++n)if(spots[n][0]==e){int q=spots[n][1],m=spots[n][2];double acc=0;for(int k=0;k<K;++k)acc+=double(gathered[size_t(q)*K+k])*decoded[size_t(m)*K+k];fp64[n]=acc;}}
 printf("CPU_REFERENCE canonical_Q2_affine_min_BF16_words%zu full_output_words%zu BLAS_F32_FP64spots%zu tail_last_row_included1\n",size_t(E)*M*K,count,spots.size());
 auto immutable=[&](){auto check=[&](const char*name,Allocation&a,const void*gold,size_t n){std::vector<uint8_t>x(n);CK(hipMemcpy(x.data(),a.p,n,hipMemcpyDeviceToHost));need(!memcmp(x.data(),gold,n),"immutable source mutated");printf("IMMUTABLE %s bytes%zu hash%016llx\n",name,n,(unsigned long long)hash(x.data(),n));};check("weights",weights,quant.data(),quant.size());check("activation",activation,input.data(),input.size()*2);check("ids_src_equals_dst",ids,permutation.data(),permutation.size()*4);check("bounds",bd,bounds.data(),bounds.size()*4);check("descriptors",ds,desc.data(),desc.size()*4);check("formats",fmt,formats.data(),E);check("pointers",ptr,pointers.data(),E*8);};
 auto qualify=[&](const char*phase){poison();launch(0);launch(1);CK(hipDeviceSynchronize());auto a=get(0),b=get(1);need(!memcmp(a.data(),b.data(),count*4),"candidate full F32 differs from current baseline");double err=0,norm=0,maxabs=0,refmax=0;for(size_t i=0;i<count;++i){double delta=double(a[i])-reference[i];err+=delta*delta;norm+=double(reference[i])*reference[i];maxabs=std::max(maxabs,std::abs(delta));refmax=std::max(refmax,std::abs(double(reference[i])));}need(norm>1e-20&&err/norm<=1e-9&&maxabs<=2e-5*std::max(1.,refmax),"independent full CPU reference error budget");double se=0,sn=0;for(size_t n=0;n<spots.size();++n){const auto t=spots[n];double val=a[size_t(permutation[t[0]*Q+t[1]])*M+t[2]],delta=val-fp64[n];se+=delta*delta;sn+=fp64[n]*fp64[n];}need(sn>1e-20&&se/sn<=1e-9,"independent FP64 spots");immutable();printf("NUMERICAL_PASS phase%s q%d words%zu bitexact1 CPU_NMSE%.12g CPU_maxabs%.12g CPU_refmax%.12g FP64_NMSE%.12g guards1 sentinels2 affine_min1\n",phase,Q,count,err/norm,maxabs,refmax,se/sn);};
 qualify("before");
 auto sustained=[&](int arm,double target,const char*phase,int window){hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));double elapsed=0;int calls=0;while(elapsed<target){CK(hipEventRecord(begin));launch(arm);CK(hipEventRecord(end));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,begin,end));elapsed+=ms;++calls;}CK(hipEventDestroy(begin));CK(hipEventDestroy(end));printf("WINDOW phase%s arm%d window%d q%d calls%d total_ms%.9g mean_ms%.9g\n",phase,arm,window,Q,calls,elapsed,elapsed/calls);};
 if(timing){sustained(0,3000,"warmup",-1);sustained(1,3000,"warmup",-1);int w=0;for(int round=0;round<2;++round)for(int arm:{0,1,1,0})sustained(arm,1000,"timing",w++);}
 qualify("after");printf("PASS fixed_Q2_down q%d mode%s F32_output1 no_extra_candidate_owner1 candidate_all_costs_included1 no_fullFFN_claim1\n",Q,argv[4]);CK(hipModuleUnload(modules[1]));CK(hipModuleUnload(modules[0]));return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
