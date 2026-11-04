#include "ggml-ds41-ffn-cohort.h"
#include <cassert>
#include <cstdio>
// Historical C sizing contract, retained independently to enforce no q1..7
// growth and exact appended upper bounds for every supported dimension.
static size_t previous(int d,int h,int r,int n){
 size_t routes=size_t(r)*n;
 size_t w=routes*d/32*36+routes*h/32*36+3*routes*h*4+6*routes*8+
 routes*d*2+2*routes*h*2+routes*d*2;
 return (w+255)/256*256+2*routes*d*4;
}
int main(){
 for(int d=256;d<=8192;d+=256)for(int h=256;h<=8192;h+=256)
 for(int n=1;n<=12;++n)for(int r=1;r*n<=72;++r){
  size_t old=previous(d,h,r,n),now=ggml_ds41_ffn_cohort_scratch_bytes(d,h,r,n);
  assert(now==old+(n>=8?1008:0));
  assert((now+127)/128*128-(old+127)/128*128==(n>=8?1024:0));
 }
 assert(!ggml_ds41_ffn_cohort_scratch_bytes(5120,2304,6,13));
 assert(!ggml_ds41_ffn_cohort_scratch_bytes(5120,2304,7,12));
 // Existing complete-wide metadata mandatory bound minus conservative native
 // kernel union, compared with retired legacy verifier nonkernel envelope.
 constexpr size_t old_wide=4522680320ULL-364777472ULL;
 constexpr size_t legacy=4191576064ULL;
 constexpr size_t added=40ULL*1024;
 static_assert(added==40960 && old_wide+added<=legacy);
 printf("PASS all dimension/route/row scratch contracts; q1..7 unchanged; raw delta1008 aligned delta1024;40layers40960 legacy_envelope_slack=%zu\n",legacy-old_wide-added);
}
