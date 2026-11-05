#include "ds4-env.cuh"
#include <initializer_list>
#include <cassert>
#include <cstdio>
int main(){
 const char*k="GGML_DS4_INDEXER_M32_CACHE_B";unsetenv(k);
 for(int n:{6144,65536,131072})assert(ds4_indexer_prefill_cache_b_enabled(true,true,2048,32,n));
 assert(!ds4_indexer_prefill_cache_b_enabled(false,true,2048,32,65536));
 assert(!ds4_indexer_prefill_cache_b_enabled(true,false,2048,32,65536));
 for(int t:{4,256,1024,2047,4096})assert(!ds4_indexer_prefill_cache_b_enabled(true,true,t,32,65536));
 for(int n:{0,128,6143,65535,131073})assert(!ds4_indexer_prefill_cache_b_enabled(true,true,2048,32,n));
 assert(!ds4_indexer_prefill_cache_b_enabled(true,true,2048,64,65536));
 setenv(k,"0",1);assert(!ds4_indexer_prefill_cache_b_enabled(true,true,2048,32,65536));
 setenv(k,"1",1);assert(ds4_indexer_prefill_cache_b_enabled(false,false,4,64,7));
 setenv(k,"",1);assert(!ds4_indexer_prefill_cache_b_enabled(true,true,2048,32,65536));unsetenv(k);
 puts("PASS prefill-local cache default, bounded family, existing explicit overrides");
}
