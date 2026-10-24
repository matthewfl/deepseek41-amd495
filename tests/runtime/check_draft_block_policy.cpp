#include "deepseek4/draft_block_policy.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
using namespace luce::common;
int main(){DSparkDraftBlockProfile p;p.paged=true;p.reference_linear=true;
 for(int b:{0,2,3,4,5})assert(dspark_effective_draft_block(b,p)==(b?b:5));
 {auto paired=p;paired.adaptive=true;paired.confidence=true;
  for(int b:{2,3,4})assert(dspark_effective_draft_block(b,paired)==b);
  for(int q:{1,2,4,5}){paired.q_cap=q;assert(dspark_effective_draft_block(2,paired)==5);}}
 for(int b:{-1,1,6,16})assert(dspark_effective_draft_block(b,p)==5);
 for(int q:{1,2,5}){auto x=p;x.q_cap=q;assert(dspark_effective_draft_block(2,x)==5);assert(dspark_effective_draft_block(3,x)==5);}
 for(int n=0;n<13;++n){auto x=p;switch(n){case 0:x.paged=false;break;case 1:x.adaptive=true;break;case 2:x.confidence=true;break;case 3:x.sampling=true;break;case 4:x.approximate=true;break;case 5:x.cluster=true;break;case 6:x.full_snapshot=true;break;case 7:x.sequential=true;break;case 8:x.overlap=true;break;case 9:x.reference_linear=false;break;case 10:x.reference_qat=true;break;case 11:x.input_rms=true;break;case 12:x.checkpoint=4;break;}assert(dspark_effective_draft_block(2,x)==x.checkpoint);assert(dspark_effective_draft_block(3,x)==x.checkpoint);assert(dspark_effective_draft_block(0,x)==x.checkpoint);}
 {auto fixed=p;fixed.q_cap=4;assert(dspark_effective_draft_block(3,fixed)==3);
  for(int b:{2,4})assert(dspark_effective_draft_block(b,fixed)==5);}
 {auto q4=p;q4.q_cap=4;q4.adaptive=q4.confidence=true;
  assert(dspark_effective_draft_block(3,q4)==3);
  for(int b:{2,4})assert(dspark_effective_draft_block(b,q4)==5);
  for(int q:{1,2,5}){auto bad=q4;bad.q_cap=q;assert(dspark_effective_draft_block(3,bad)==5);}
  for(int n=0;n<10;++n){auto bad=q4;switch(n){case 0:bad.adaptive=false;break;case 1:bad.confidence=false;break;case 2:bad.paged=false;break;case 3:bad.sampling=true;break;case 4:bad.approximate=true;break;case 5:bad.cluster=true;break;case 6:bad.full_snapshot=true;break;case 7:bad.sequential=true;break;case 8:bad.overlap=true;break;case 9:bad.reference_linear=false;break;}assert(dspark_effective_draft_block(3,bad)==5);}}
 puts("PASS effective draft block strict local q3 and fixed/paired q4/B3 guards");}
