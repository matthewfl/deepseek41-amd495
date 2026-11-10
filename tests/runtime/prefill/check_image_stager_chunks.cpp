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
 puts("PASS V4.1 whole image block chunks, 512/1024/2048 budgets, no dropped rows");
}
