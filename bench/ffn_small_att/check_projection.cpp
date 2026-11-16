// Host-only diagnostic. Loads the unchanged production ELF, no new GPU kernels.
#include <hip/hip_runtime.h>
#include "ggml.h"
#include "ggml-quants.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <vector>
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
#define HC(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(std::string(#x)+": "+hipGetErrorString(e));}while(0)
constexpr int E=384,T=4096,R=6,K=5120,M=2304,Rows=T*R,Desc=E*2+1;
constexpr size_t RowBytes=K/256*sizeof(block_iq2_xxs),MatrixBytes=M*RowBytes;
static uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
static uint16_t bf(float x){uint32_t b;std::memcpy(&b,&x,4);return uint16_t((b+0x7fff+((b>>16)&1))>>16);}
static float fp(uint16_t h){uint32_t b=uint32_t(h)<<16;float f;std::memcpy(&f,&b,4);return f;}
static void make_row(block_iq2_xxs*out,int expert,int role,int row){
 for(int b=0;b<K/256;++b){out[b].d=uint16_t(0x0c00+(mix(expert*400009u+role*300007u+row*23u+b)%4)*0x100);
  for(int j=0;j<32;++j)out[b].qs[j]=uint16_t(mix(expert*400009u+role*300007u+row*163u+b*37u+j));}
}
static uint64_t hash(const void*p,size_t n){auto b=(const uint8_t*)p;uint64_t h=1469598103934665603ull;for(size_t i=0;i<n;++i)h=(h^b[i])*1099511628211ull;return h;}
struct Dev{void*p=nullptr;size_t n;explicit Dev(size_t s):n(s){HC(hipMalloc(&p,n));}~Dev(){if(p){auto e=hipFree(p);(void)e;}}Dev(const Dev&)=delete;};
int main(int argc,char**argv){try{
 need(argc==4 || (argc==5 && std::string(argv[4])=="--plan"),"usage: check-projection current-mmb.hsaco mangled-symbol layer-counts.txt [--plan]");
 std::array<int,E>formats{},q{};std::vector<uint64_t>cum;uint64_t total=0;std::ifstream counts(argv[3]);
 for(int e=0;e<E;++e){int id;uint64_t c;need(bool(counts>>id>>formats[e]>>c)&&id==e,"counts inventory");total+=c;cum.push_back(total);}
 std::vector<std::vector<int>>byexpert(E);std::vector<int>owner(Rows);
 for(int i=0;i<Rows;++i){auto p=uint64_t((uint64_t(i)*7919)%(6*8192))*total/(6*8192);int e=int(std::upper_bound(cum.begin(),cum.end(),p)-cum.begin());byexpert[e].push_back(i);owner[i]=e;++q[e];}
 std::vector<int>bounds(E+1),src,dst;std::vector<uint32_t>desc(Desc,UINT32_MAX);size_t nd=0;int active=0,validroutes=0;
 for(int e=0;e<E;++e){bounds[e+1]=bounds[e]+q[e];for(int id:byexpert[e]){src.push_back(id/R);dst.push_back(id);}if(q[e]>0&&q[e]<65){desc[nd++]=uint32_t(e);if(formats[e]==16){++active;validroutes+=q[e];}}}
 need(src.size()==Rows&&nd<=Desc&&active==223&&validroutes==5271,"exact controlled replay census changed");
 const size_t logical=active*MatrixBytes*2+size_t(T)*K*2+size_t(Rows)*M*6+src.size()*8+(E+1)*4+Desc*4+E*17+4096;
 std::cout<<"PLAN tokens="<<T<<" active_SMALL_IQ2="<<active<<" valid_routes="<<validroutes<<" total_small_descriptors="<<nd<<" grid=36x769 block=256 payload_bytes="<<active*MatrixBytes*2<<" total_explicit_device_bytes_upper="<<logical<<std::endl;
 if(argc==5)return 0;
 // Refuse before allocating when this diagnostic would consume the host guard.
 size_t available=0;{std::ifstream f("/proc/meminfo");std::string k,unit;uint64_t n;while(f>>k>>n>>unit)if(k=="MemAvailable:")available=n*1024;}
 need(available>logical+size_t(8)*1024*1024*1024,"insufficient MemAvailable plus 8 GiB guard");
 hipModule_t module;HC(hipModuleLoad(&module,argv[1]));hipFunction_t function;HC(hipModuleGetFunction(&function,module,argv[2]));
 int regs=0,shared=0,local=0;HC(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS,function));HC(hipFuncGetAttribute(&shared,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,function));HC(hipFuncGetAttribute(&local,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,function));std::cout<<"ATTR regs="<<regs<<" shared="<<shared<<" local="<<local<<std::endl;
 hipStream_t stream;HC(hipStreamCreate(&stream));
 std::vector<std::unique_ptr<Dev>>weights;std::array<const void*,E>gate{},up{};std::vector<std::pair<int,int>>weight_indices;
 std::vector<block_iq2_xxs>staging(M*K/256);
 for(int e=0;e<E;++e)if(formats[e]==16&&q[e]>0&&q[e]<65)for(int role=0;role<2;++role){for(int row=0;row<M;++row)make_row(staging.data()+row*K/256,e,role,row);weights.emplace_back(new Dev(MatrixBytes));HC(hipMemcpy(weights.back()->p,staging.data(),MatrixBytes,hipMemcpyHostToDevice));weight_indices.emplace_back(e,role);(role?up:gate)[e]=weights.back()->p;}
 Dev x(size_t(T)*K*2),hidden(size_t(Rows)*M*2+128),reference(size_t(Rows)*M*4+128),gp(E*8),uptr(E*8),sf(E),sb((E+1)*4),ss(Rows*4),sd(Rows*4),de(Desc*4);
 std::vector<uint16_t>input(size_t(T)*K);for(size_t i=0;i<input.size();++i)input[i]=bf((int(mix(uint32_t(i))%1025)-512)/1024.f);
 std::array<uint8_t,E>fmt;for(int e=0;e<E;++e)fmt[e]=uint8_t(formats[e]);
 auto put=[](Dev&d,const void*p,size_t n){HC(hipMemcpy(d.p,p,n,hipMemcpyHostToDevice));};
 put(x,input.data(),input.size()*2);put(gp,gate.data(),E*8);put(uptr,up.data(),E*8);put(sf,fmt.data(),E);put(sb,bounds.data(),(E+1)*4);put(ss,src.data(),Rows*4);put(sd,dst.data(),Rows*4);put(de,desc.data(),Desc*4);
 const uint8_t*wg=nullptr,*wu=nullptr;const void*const*g=(const void*const*)gp.p,*u=(const void*const*)uptr.p;size_t eb=0;const uint16_t*xh=(const uint16_t*)x.p;float*d=(float*)reference.p;uint16_t*dh=(uint16_t*)hidden.p;bool store=true;const int32_t*is=(const int32_t*)ss.p,*id=(const int32_t*)sd.p,*b=(const int32_t*)sb.p;const uint32_t*ds=(const uint32_t*)de.p;int m=M,k=K;float limit=10;const uint8_t*f=(const uint8_t*)sf.p;
 void*args[]={&wg,&wu,&g,&u,&eb,&xh,&d,&dh,&store,&is,&id,&b,&ds,&m,&k,&limit,&f};
 auto launch=[&](){HC(hipModuleLaunchKernel(function,M/64,Desc,1,256,1,1,0,stream,args,nullptr));HC(hipStreamSynchronize(stream));};
 HC(hipMemset(reference.p,0x7f,reference.n));HC(hipMemset(hidden.p,0xa5,hidden.n));launch();store=false;launch();
 // All active words: independent F32-store round versus production BF16 store.
 std::vector<float>rf(M);std::vector<uint16_t>hf(M);size_t checked=0;
 auto validate_outputs=[&](){for(int route=0;route<Rows;++route){int e=owner[route];HC(hipMemcpy(hf.data(),(uint8_t*)hidden.p+size_t(route)*M*2,M*2,hipMemcpyDeviceToHost));
  if(formats[e]==16&&q[e]<65){HC(hipMemcpy(rf.data(),(uint8_t*)reference.p+size_t(route)*M*4,M*4,hipMemcpyDeviceToHost));for(int j=0;j<M;++j){need(std::isfinite(rf[j])&&hf[j]==bf(rf[j]),"full F32/BF16 output mismatch");++checked;}}
  else for(auto h:hf)need(h==0xa5a5,"wrong expert/format output written");}};validate_outputs();
 std::array<uint8_t,128>guard;HC(hipMemcpy(guard.data(),(uint8_t*)hidden.p+size_t(Rows)*M*2,128,hipMemcpyDeviceToHost));for(auto v:guard)need(v==0xa5,"output guard");
 // Independent canonical decode->BF16 double accumulation, including tail routes.
 double se=0,en=0,maxerr=0;int spots=0;std::array<block_iq2_xxs,K/256>row;std::array<float,K>decoded;
 for(int e=0;e<E&&spots<64;++e)if(formats[e]==16&&q[e]>0&&q[e]<65)for(int which=0;which<2&&spots<64;++which){int route=byexpert[e][which?q[e]-1:0],column=which?M-1:(e*137)%M;double dots[2]={};for(int role=0;role<2;++role){make_row(row.data(),e,role,column);dequantize_row_iq2_xxs(row.data(),decoded.data(),K);for(int z=0;z<K;++z)dots[role]+=double(fp(bf(decoded[z])))*fp(input[size_t(route/R)*K+z]);}
  double gateval=std::min(dots[0],10.0),upval=std::clamp(dots[1],-10.0,10.0),expected=gateval/(1+std::exp(-gateval))*upval;uint16_t got;HC(hipMemcpy(&got,(uint8_t*)hidden.p+(size_t(route)*M+column)*2,2,hipMemcpyDeviceToHost));double error=fp(got)-expected;se+=error*error;en+=expected*expected;maxerr=std::max(maxerr,std::abs(error));++spots;}
 std::cout<<"ORACLE full_words="<<checked<<" fp64_spots="<<spots<<" nmse="<<se/std::max(en,1e-30)<<" maxabs="<<maxerr<<std::endl;need(spots==64&&se/std::max(en,1e-30)<1e-4&&maxerr<0.01,"FP64 oracle");
 // Third matching launch is the one ATT target, same full grid and BF16 output.
 launch();validate_outputs();
 for(size_t i=0;i<weights.size();++i){HC(hipMemcpy(staging.data(),weights[i]->p,MatrixBytes,hipMemcpyDeviceToHost));for(int r=0;r<M;++r){std::array<block_iq2_xxs,K/256>expected;make_row(expected.data(),weight_indices[i].first,weight_indices[i].second,r);need(!std::memcmp(expected.data(),staging.data()+r*K/256,RowBytes),"weight immutable bytes");}}
 std::vector<uint16_t>input_after(input.size());HC(hipMemcpy(input_after.data(),x.p,x.n,hipMemcpyDeviceToHost));need(input_after==input,"input immutable");
 auto immutable=[&](Dev&dv,const void*expected,size_t n){std::vector<uint8_t>actual(n);HC(hipMemcpy(actual.data(),dv.p,n,hipMemcpyDeviceToHost));need(!std::memcmp(actual.data(),expected,n),"metadata immutable");};
 immutable(gp,gate.data(),E*8);immutable(uptr,up.data(),E*8);immutable(sf,fmt.data(),E);immutable(sb,bounds.data(),(E+1)*4);immutable(ss,src.data(),Rows*4);immutable(sd,dst.data(),Rows*4);immutable(de,desc.data(),Desc*4);
 HC(hipMemcpy(guard.data(),(uint8_t*)hidden.p+size_t(Rows)*M*2,128,hipMemcpyDeviceToHost));for(auto v:guard)need(v==0xa5,"post output guard");
 HC(hipMemcpy(guard.data(),(uint8_t*)reference.p+size_t(Rows)*M*4,128,hipMemcpyDeviceToHost));for(auto v:guard)need(v==0x7f,"reference output guard");
 std::cout<<"PASS full-production-SMALL-grid independent-payload projection-only; no fullFFN/performance claim"<<std::endl;HC(hipStreamDestroy(stream));HC(hipModuleUnload(module));return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 1;}}
