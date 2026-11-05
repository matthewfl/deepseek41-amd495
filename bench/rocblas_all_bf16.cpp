// Exact-shape rocBLAS ALL diagnostic; no runtime policy changes.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocblas/rocblas.h>
#include <rocblas/internal/rocblas-beta.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define H(x) do {auto s=(x);if(s!=hipSuccess)throw std::runtime_error(hipGetErrorString(s));}while(0)
#define R(x) do {auto s=(x);if(s!=rocblas_status_success)throw std::runtime_error(std::string(#x)+" status="+std::to_string(s));}while(0)
struct Buffer {void*p=nullptr;Buffer(size_t n){H(hipMalloc(&p,n));}~Buffer(){hipFree(p);}};
static double time_call(const std::function<void()>&fn,int reps){hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));fn();H(hipDeviceSynchronize());std::vector<float> v;for(int j=0;j<reps;j++){H(hipEventRecord(a));fn();H(hipEventRecord(b));H(hipEventSynchronize(b));float t;H(hipEventElapsedTime(&t,a,b));v.push_back(t);}H(hipEventDestroy(a));H(hipEventDestroy(b));std::sort(v.begin(),v.end());return v[v.size()/2];}
static double sustained(const std::function<void()>&fn,double&total){double estimate=time_call(fn,1);int reps=std::max(1,int(std::ceil(250/std::max(estimate,.001))));hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));H(hipEventRecord(a));for(int i=0;i<reps;i++)fn();H(hipEventRecord(b));H(hipEventSynchronize(b));float t;H(hipEventElapsedTime(&t,a,b));H(hipEventDestroy(a));H(hipEventDestroy(b));total+=t;return t/reps;}
int main(int argc,char**argv)try{
 if(argc!=3)throw std::runtime_error("usage: rocblas-all out_b|shared_gu N");std::string role=argv[1];int n=std::stoi(argv[2]);if((role!="out_b"&&role!="shared_gu")||(n!=1024&&n!=2048&&n!=4096&&n!=8192))throw std::runtime_error("unsupported shape");int m=role=="out_b"?5120:2304,k=role=="out_b"?8192:5120;const size_t na=size_t(m)*k,nb=size_t(n)*k,nc=size_t(m)*n,cap=256u<<20;
 // Real aligned allocations avoid relying on undocumented null-pointer query acceptance.
 Buffer a(na*2),b(nb*2),c(nc*2);rocblas_handle h;R(rocblas_create_handle(&h));float alpha=1,beta=0;auto dt=rocblas_datatype_bf16_r;
#define PARAM h,rocblas_operation_transpose,rocblas_operation_none,m,n,k,&alpha,a.p,dt,k,rocblas_stride(na),b.p,dt,k,rocblas_stride(nb),&beta,c.p,dt,m,rocblas_stride(nc),c.p,dt,m,rocblas_stride(nc),1,rocblas_datatype_f32_r
 int count=0;R(rocblas_gemm_strided_batched_ex_get_solutions(PARAM,rocblas_gemm_algo_solution_index,0,nullptr,&count));std::vector<int> ids(count);R(rocblas_gemm_strided_batched_ex_get_solutions(PARAM,rocblas_gemm_algo_solution_index,0,ids.data(),&count));ids.resize(count);
 auto call=[&](int id,bool def){return (rocblas_gemm_strided_batched_ex)(PARAM,def?rocblas_gemm_algo_standard:rocblas_gemm_algo_solution_index,def?0:id,0);};
 std::vector<int> eligible;int rejected=0;size_t maxbytes=0;
 auto filter=[&](int id,bool def){R(rocblas_start_device_memory_size_query(h));auto status=call(id,def);size_t bytes=0;R(rocblas_stop_device_memory_size_query(h,&bytes));bool ok=(status==rocblas_status_success||status==rocblas_status_size_increased||status==rocblas_status_size_unchanged)&&bytes<=cap;std::printf("FILTER default=%d signed_id=%d status=%d workspace=%zu eligible=%d\n",def,id,int(status),bytes,ok);if(ok)maxbytes=std::max(maxbytes,bytes);return ok;};
 if(!filter(0,true))throw std::runtime_error("default exceeds workspace or query failed");for(int id:ids){if(filter(id,false))eligible.push_back(id);else rejected++;}
 char version[256]={};R(rocblas_get_version_string(version,sizeof(version)));std::printf("ENUM role=%s M=%d N=%d K=%d TN=1 batch=1 input=BF16 output=BF16 accum=F32 version=%s all=%d eligible=%zu rejected=%d workspace_cap=%zu operands_allocated_bytes=%zu\n",role.c_str(),m,n,k,version,count,eligible.size(),rejected,cap,2*(na+nb+nc));fflush(stdout);
 if(std::getenv("DS41_ROC_QUERY_ONLY")){std::puts("QUERY_ONLY gemm_kernels=0 input_conversion_kernels=0");R(rocblas_destroy_handle(h));return 0;}
 Buffer workspace(std::max(size_t(1),maxbytes));R(rocblas_set_workspace(h,workspace.p,std::max(size_t(1),maxbytes)));
 std::mt19937 gen(17421);std::uniform_real_distribution<float> dist(-.1,.1);std::vector<hip_bfloat16> ha(na),hb(nb);for(auto&v:ha)v=hip_bfloat16(dist(gen));for(auto&v:hb)v=hip_bfloat16(dist(gen));H(hipMemcpy(a.p,ha.data(),na*2,hipMemcpyHostToDevice));H(hipMemcpy(b.p,hb.data(),nb*2,hipMemcpyHostToDevice));
 std::vector<std::pair<double,int>> ranking;int timed=0;const double budget=std::getenv("DS41_ROC_SCREEN_SECONDS")?std::stod(std::getenv("DS41_ROC_SCREEN_SECONDS")):20;if(!(budget>0&&budget<=120))throw std::runtime_error("invalid screen budget");auto start=std::chrono::steady_clock::now();
 for(int id:eligible){if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>budget)break;try{double ms=time_call([&]{R(call(id,false));},3);timed++;ranking.emplace_back(ms,id);std::printf("CANDIDATE signed_id=%d ms=%.9g\n",id,ms);}catch(const std::exception&e){std::printf("FAILED signed_id=%d error=%s\n",id,e.what());}}
 if(ranking.empty())throw std::runtime_error("no working candidates");std::sort(ranking.begin(),ranking.end());int best=ranking[0].second;double bestms=INFINITY;for(size_t j=0;j<std::min(size_t(3),ranking.size());j++){int id=ranking[j].second;double total=0;std::vector<double> v;while(v.size()<3||total<600)v.push_back(sustained([&]{R(call(id,false));},total));std::sort(v.begin(),v.end());std::printf("STABLE signed_id=%d median_ms=%.9g total_ms=%.9g\n",id,v[v.size()/2],total);if(v[v.size()/2]<bestms){bestms=v[v.size()/2];best=id;}}
 double totals[2]={};std::vector<double> windows[2];for(int pass=0;pass<8&&(pass<3||totals[0]<600||totals[1]<600);pass++)for(int j=0;j<2;j++){int mode=(j+pass)%2;windows[mode].push_back(sustained([&]{R(call(best,mode==0));},totals[mode]));}
 std::vector<hip_bfloat16> reference(nc),candidate(nc);R(call(0,true));H(hipMemcpy(reference.data(),c.p,nc*2,hipMemcpyDeviceToHost));R(call(best,false));H(hipMemcpy(candidate.data(),c.p,nc*2,hipMemcpyDeviceToHost));double err=0,energy=0,maxabs=0,fp[2]={},fpe=0;for(size_t i=0;i<nc;i++){double x=float(reference[i]),y=float(candidate[i]);if(!std::isfinite(x)||!std::isfinite(y))throw std::runtime_error("nonfinite");err+=(x-y)*(x-y);energy+=x*x;maxabs=std::max(maxabs,std::abs(x-y));}
 for(int s=0;s<64;s++){int row=(s*7919+17)%m,col=(s*131+7)%n;double exact=0;for(int z=0;z<k;z++)exact+=double(float(ha[size_t(row)*k+z]))*float(hb[size_t(col)*k+z]);size_t i=size_t(col)*m+row;fp[0]+=std::pow(float(reference[i])-exact,2);fp[1]+=std::pow(float(candidate[i])-exact,2);fpe+=exact*exact;}
 if(err/std::max(energy,1e-300)>1e-5||fp[0]/fpe>1e-5||fp[1]/fpe>1e-5)throw std::runtime_error("numerical gate failed");for(auto&v:windows)std::sort(v.begin(),v.end());double md=windows[0][windows[0].size()/2],mb=windows[1][windows[1].size()/2],ops=2.*m*n*k;std::printf("RESULT complete=%d timed=%d eligible=%zu best_signed_id=%d default_ms=%.9g tuned_ms=%.9g default_TF=%.9g tuned_TF=%.9g default_sustained_ms=%.9g tuned_sustained_ms=%.9g full_NMSE=%.12g maxabs=%.9g FP64_samples=64 FP64_default_NMSE=%.12g FP64_tuned_NMSE=%.12g finite=1\n",timed==int(eligible.size()),timed,eligible.size(),best,md,mb,ops/(md*1e9),ops/(mb*1e9),totals[0],totals[1],err/energy,maxabs,fp[0]/fpe,fp[1]/fpe);R(rocblas_destroy_handle(h));return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
