#include "ds41_mixed_ffn.cuh"
extern "C" int ds41_mixed_ffn(const uint64_t *p,const uint8_t*f,const int32_t*ids,
 const float*x,const float*r,float*y,ds41_mixed::Workspace*w,int dim,int inter,
 int routes,int experts,int64_t stride,float limit,void*stream) {
 return (int)ds41_mixed::launch(p,f,ids,x,r,y,*w,dim,inter,routes,experts,stride,
 limit,reinterpret_cast<hipStream_t>(stream));
}
