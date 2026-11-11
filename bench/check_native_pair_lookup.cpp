// Host-only exhaustive packet/layout validation. No performance claim.
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <cstdint>
#define CK(x) do{hipError_t status=(x);if(status!=hipSuccess)throw std::runtime_error(hipGetErrorString(status));}while(0)
static void need(bool v,const char*s){if(!v)throw std::runtime_error(s);}
struct Owner {void*raw=nullptr,*data=nullptr;size_t bytes;Owner(size_t n):bytes(n){CK(hipMalloc(&raw,n+512));data=(char*)raw+256;CK(hipMemset(raw,0xa7,n+512));}void check(){unsigned char v[512];CK(hipMemcpy(v,raw,256,hipMemcpyDeviceToHost));CK(hipMemcpy(v+256,(char*)data+bytes,256,hipMemcpyDeviceToHost));for(auto b:v)need(b==0xa7,"output guard changed");}~Owner(){if(raw&&hipFree(raw)!=hipSuccess)std::abort();}};
int main(int argc,char**argv)try{
 need(argc==3,"candidateELF outputTableBinary");hipModule_t module;CK(hipModuleLoad(&module,argv[1]));hipFunction_t init,probe;CK(hipModuleGetFunction(&init,module,"native_pair_cache_init"));CK(hipModuleGetFunction(&probe,module,"native_pair_decode_probe"));hipDeviceptr_t address;size_t bytes;CK(hipModuleGetGlobal(&address,&bytes,module,"native_pair_cache"));need(bytes==262656,"exact guarded table size");
 // Every consumer follows completion of initialization on the same stream.
 hipStream_t stream;CK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));CK(hipEventRecord(begin,stream));CK(hipModuleLaunchKernel(init,256,1,1,256,1,1,0,stream,nullptr,nullptr));CK(hipEventRecord(end,stream));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,begin,end));printf("INIT table_bytes%zu startup_ms%.9g\n",bytes,ms);
 std::vector<uint32_t>table(bytes/4),after(bytes/4);CK(hipMemcpy(table.data(),(void*)address,bytes,hipMemcpyDeviceToHost));for(size_t i=0;i<64;++i)need(table[i]==0xa7a7a7a7u&&table[64+65536+i]==0xa7a7a7a7u,"table guard changed");
 constexpr size_t n=262144,words=n*4;Owner canonical(words*4),lookup(words*4);void*cp=canonical.data,*lp=lookup.data;void*args[]={&cp,&lp};CK(hipModuleLaunchKernel(probe,n/256,1,1,256,1,1,0,stream,args,nullptr));CK(hipStreamSynchronize(stream));std::vector<uint32_t>a(words),b(words);CK(hipMemcpy(a.data(),canonical.data,words*4,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),lookup.data,words*4,hipMemcpyDeviceToHost));need(!memcmp(a.data(),b.data(),words*4),"GPU canonical and lookup packets differ");canonical.check();lookup.check();CK(hipMemcpy(after.data(),(void*)address,bytes,hipMemcpyDeviceToHost));need(table==after,"table modified by consumers");
 FILE*f=fopen(argv[2],"wb");need(f,"table output open");need(fwrite(table.data()+64,4,65536,f)==65536,"table output write");need(fclose(f)==0,"table output close");printf("PASS native_pair_decode all65536entries fourPacketPositions mixedOtherBytes words%zu BF16values%zu bitexact1 tableImmutable1 allGuards1 noFullFFNclaim1\n",words,words*2);CK(hipEventDestroy(begin));CK(hipEventDestroy(end));CK(hipStreamDestroy(stream));CK(hipModuleUnload(module));return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
