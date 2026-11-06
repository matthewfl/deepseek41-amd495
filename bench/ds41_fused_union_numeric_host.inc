#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#define CHECKHIP(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
struct Buf{void*p;size_t n;Buf(size_t z):n(z){CHECKHIP(hipMalloc(&p,n));}~Buf(){hipFree(p);}void put(const void*x){CHECKHIP(hipMemcpy(p,x,n,hipMemcpyHostToDevice));}};
static float f16(float x){return __half2float(__float2half_rn(x));}
static uint16_t bits(float x){half h=__float2half_rn(x);return __builtin_bit_cast(uint16_t,h);}
static void run_case(const std::vector<int>&capt,int rows,int compressed,float magnitude,float sink,const char*name){
 constexpr int D=512,H=64,CAP=1216;int rawN=128+rows-1,groups=(rows+1)/2,nkv=rawN+32768;
 std::mt19937 rng(71931+rows+compressed);std::uniform_int_distribution<int>rnd(-31,31);
 std::vector<uint16_t>q(size_t(rows)*H*D),kv(size_t(nkv)*D);for(auto&x:q)x=bits(rnd(rng)*magnitude/32);for(auto&x:kv)x=bits(rnd(rng)*magnitude/32);
 auto val=[](uint16_t x){return __half2float(__builtin_bit_cast(half,x));};
 std::vector<std::vector<int>> selected(rows);for(int r=0;r<rows;r++){for(int i=0;i<128;i++)selected[r].push_back(r+i);for(int i=0;i<compressed;i++){int id=capt[r*512+i];if(id<0||id>=((65024+r+1)/2))throw std::runtime_error("captured causal frontier");selected[r].push_back(rawN+id);}}
 std::vector<int>uni(size_t(groups)*CAP,-1),lens(groups);std::vector<uint16_t>mem(size_t(groups)*CAP);for(int g=0;g<groups;g++){std::set<int>u;for(int r=g*2;r<std::min(rows,g*2+2);r++)u.insert(selected[r].begin(),selected[r].end());lens[g]=u.size();if(lens[g]>CAP)throw std::runtime_error("union capacity");int i=0;for(int id:u){uni[g*CAP+i]=id;for(int r=g*2;r<std::min(rows,g*2+2);r++)if(std::find(selected[r].begin(),selected[r].end(),id)!=selected[r].end())mem[g*CAP+i]|=1u<<(r-g*2);i++;}}
 std::vector<float>sinks(H);for(int h=0;h<H;h++)sinks[h]=sink+(h%3)*.125f;
 Buf dq(q.size()*2),dk(kv.size()*2),du(uni.size()*4),dm(mem.size()*2),dl(lens.size()*4),ds(H*4),out(size_t(rows)*H*D*4);dq.put(q.data());dk.put(kv.data());du.put(uni.data());dm.put(mem.data());dl.put(lens.data());ds.put(sinks.data());
#ifdef DS41_SINGLE_QUERY
 std::vector<int>directids(rows*512,-1),directbounds(rows*4),directcounts(rows,compressed);for(int r=0;r<rows;r++){directbounds[r*4]=r;directbounds[r*4+1]=r+127;for(int j=0;j<compressed;j++)directids[r*512+j]=selected[r][128+j];}Buf ddi(directids.size()*4),ddb(directbounds.size()*4),ddc(directcounts.size()*4);ddi.put(directids.data());ddb.put(directbounds.data());ddc.put(directcounts.data());
 ds41_fused_union_probe<<<dim3(1,rows),512>>>((float*)out.p,(uint16_t*)dq.p,(uint16_t*)dk.p,nullptr,(int*)ddi.p,nullptr,(int*)ddc.p,(int*)ddb.p,rows,512,0,H*D,D,H*D,D,0,0,0,0,0,0,1.4426950408889634f/std::sqrt(512.f),D,(float*)ds.p);
#else
 ds41_fused_union_probe<<<dim3(2,groups),512>>>((float*)out.p,(uint16_t*)dq.p,(uint16_t*)dk.p,nullptr,(int*)du.p,(uint16_t*)dm.p,(int*)dl.p,nullptr,rows,CAP,0,H*D,D,H*D,D,0,0,0,0,0,0,1.4426950408889634f/std::sqrt(512.f),D,(float*)ds.p);
#endif
 CHECKHIP(hipGetLastError());CHECKHIP(hipDeviceSynchronize());std::vector<float>got(size_t(rows)*H*D);CHECKHIP(hipMemcpy(got.data(),out.p,out.n,hipMemcpyDeviceToHost));
#ifdef DS41_COMPARE_OLD
 Buf oldout(out.n);ds41_fused_union_old<<<dim3(2,groups),512>>>((float*)oldout.p,(uint16_t*)dq.p,(uint16_t*)dk.p,nullptr,(int*)du.p,(uint16_t*)dm.p,(int*)dl.p,nullptr,rows,CAP,0,H*D,D,H*D,D,0,0,0,0,0,0,1.4426950408889634f/std::sqrt(512.f),D,(float*)ds.p);CHECKHIP(hipGetLastError());CHECKHIP(hipDeviceSynchronize());std::vector<float>previous(got.size());CHECKHIP(hipMemcpy(previous.data(),oldout.p,oldout.n,hipMemcpyDeviceToHost));size_t mismatch=0;for(size_t j=0;j<got.size();j++)mismatch+=__builtin_bit_cast(uint32_t,previous[j])!=__builtin_bit_cast(uint32_t,got[j]);printf("OLD_IDENTITY %s words%zu mismatches%zu\n",name,got.size(),mismatch);if(mismatch)throw std::runtime_error("ownership changed outputbits");
#endif
 double eglobal=0,nglobal=0,efp=0,nfp=0,maxglobal=0,maxfp=0;const double scale=1/std::sqrt(512.);int n=128+compressed;
 for(int r=0;r<rows;r++)for(int h=0;h<H;h++){
  std::vector<float>scores(n),prob(n);std::vector<double>exact(n);float mx=sinks[h];double md=sinks[h];for(int i=0;i<n;i++){float a=0;double b=0;int id=selected[r][i];for(int d=0;d<D;d++){float x=val(q[(size_t(r)*H+h)*D+d]),y=val(kv[size_t(id)*D+d]);a=std::fma(x,y,a);b+=double(x)*y;}scores[i]=a*float(scale);exact[i]=b*scale;mx=std::max(mx,scores[i]);md=std::max(md,exact[i]);}
  float den=std::exp(sinks[h]-mx);double dend=std::exp(double(sinks[h])-md);for(int i=0;i<n;i++){float z=std::exp(scores[i]-mx);den+=z;prob[i]=f16(z);exact[i]=std::exp(exact[i]-md);dend+=exact[i];}
  for(int d=0;d<D;d++){float a=0;double b=0;for(int i=0;i<n;i++){float y=val(kv[size_t(selected[r][i])*D+d]);a=std::fma(prob[i],y,a);b+=exact[i]*y;}double ref=a/den,fp=b/dend,z=got[(size_t(r)*H+h)*D+d];if(!std::isfinite(z))throw std::runtime_error("nonfinite output");eglobal+=(z-ref)*(z-ref);nglobal+=ref*ref;efp+=(z-fp)*(z-fp);nfp+=fp*fp;maxglobal=std::max(maxglobal,std::abs(z-ref));maxfp=std::max(maxfp,std::abs(z-fp));}
 }
 double nmse=eglobal/std::max(nglobal,1e-30),dnmse=efp/std::max(nfp,1e-30);printf("CASE %s rows%d selected%d union0%d magnitude%.3g sink%.3g output_words%zu globalF16P_NMSE%.12g maxabs%.12g FP64full_NMSE%.12g maxabs%.12g finite1 owner_bytes%zu\n",name,rows,compressed,lens[0],magnitude,sink,got.size(),nmse,maxglobal,dnmse,maxfp,dq.n+dk.n+du.n+dm.n+dl.n+ds.n+out.n);fflush(stdout);
 if(nmse>1e-4||dnmse>1e-4)throw std::runtime_error("gross numerical failure; root reviews tighter quality");
}
int main(int argc,char**argv)try{if(argc!=2)throw std::runtime_error("usage actual_selection.i32");std::ifstream f(argv[1],std::ios::binary);std::vector<int>ids(512*512);f.read((char*)ids.data(),ids.size()*4);if(f.gcount()!=int(ids.size()*4))throw std::runtime_error("selection size");
 run_case(ids,2,512,.08f,-4,"actualpair");run_case(ids,1,512,.08f,-4,"singlequery");run_case(ids,3,512,.08f,-4,"oddtail");run_case(ids,2,7,.1f,-4,"partialcompressed");run_case(ids,2,0,.1f,-4,"rawonly");run_case(ids,2,512,.8f,-1000,"logitstress");run_case(ids,2,512,.8f,1000,"sinkdominated");puts("PASS diagnostic numeric broadsanity only; no timing/productionqualityclaim");return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
