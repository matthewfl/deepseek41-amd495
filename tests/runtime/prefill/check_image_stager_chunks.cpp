#include "deepseek4/deepseek4_image_spans.h"
#include <cassert>
#include <cstdio>
using namespace luce;
int main(){
 vision::TokenSpan spans[]={{10,10,1033,1034},{1400,1400,1463,1464}};
 vision::ImageSpanView view{spans,2};
 assert(vision::valid_image_spans(view,1500));
 for(int budget:{512,1024,2048}){
  int pos=0;
  while(pos<1500){
   int count=vision::staged_prefill_chunk(view,pos,1500-pos,budget,6);
   assert(count>=6&&count<=2048&&pos+count<=1500);
   for(auto span:spans)assert(!(pos<span.block_end&&pos+count>span.block_begin)||
      (pos<=span.block_begin&&pos+count>=span.block_end));
   pos+=count;
  }
  assert(pos==1500);
 }
 vision::TokenSpan invalid{0,0,1024,1025};
 assert(!vision::valid_image_spans({&invalid,1},1025));
 // Exercise every image offset around the 1280-row tier, including the
 // former overflow: 256 text + 1024 image + 1 tail must take 256 then 1025.
 for(int before=0;before<=1300;++before)for(int tail=1;tail<=10;++tail){
  vision::TokenSpan image{uint64_t(before),uint64_t(before),uint64_t(before+1023),uint64_t(before+1024)};
  const int total=before+1024+tail;int pos=0;
  while(pos<total){
   const int n=vision::staged_prefill_chunk({&image,1},pos,total-pos,1280,6,1280);
   assert(n>=6&&n<=1280&&pos+n<=total);
   assert(!(pos<image.block_end&&pos+n>image.block_begin)||
          (pos<=image.block_begin&&pos+n>=image.block_end));
   pos+=n;
  }
  assert(pos==total);
 }
 puts("PASS V4.1 whole image block chunks, 512/1024/2048 budgets, no dropped rows");
}
