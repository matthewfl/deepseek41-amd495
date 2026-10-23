// Host-only transport double: exercises the production observer's eligibility,
// strided readback/packing, limits, arm and no-overwrite contracts without HIP.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
constexpr int GGML_OP_MUL_MAT=1,GGML_TYPE_F32=1,GGML_TYPE_MXFP8=2;
struct ggml_tensor {int op=0,type=0;int64_t ne[4]={1,1,1,1};size_t nb[4]={4,4,4,4};void *data=nullptr;char name[128]={};ggml_tensor *src[2]={};size_t view_offs=0;ggml_tensor *view_src=nullptr;};
size_t ggml_nelements(const ggml_tensor *t){return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3];}
size_t ggml_nbytes(const ggml_tensor *t){size_t n=4;for(int i=0;i<4;++i)n+=(t->ne[i]-1)*t->nb[i];return n;}
struct ggml_backend_cuda_context {int device=0;int stream(){return 0;}};
using cudaStreamCaptureStatus=int;
constexpr int cudaStreamCaptureStatusNone=0,cudaMemcpyDeviceToHost=0;
int cudaStreamIsCapturing(int,int *s){*s=0;return 0;}
int cudaMemcpyAsync(void *d,const void *s,size_t n,int,int){std::memcpy(d,s,n);return 0;}
int cudaStreamSynchronize(int){return 0;}
#define CUDA_CHECK(x) assert((x)==0)
#define GGML_LOG_INFO(...) std::fprintf(stderr,__VA_ARGS__)
#define GGML_LOG_ERROR(...) std::fprintf(stderr,__VA_ARGS__)
#include "../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds41-dense-capture.cuh"
int main(){
 auto root=std::filesystem::temp_directory_path()/("ds41-dense-host-"+std::to_string(std::rand()));
 assert(std::filesystem::create_directory(root));setenv("LUCE_DS41_DENSE_CAPTURE_DIR",root.c_str(),1);
 ggml_backend_cuda_context ctx;ggml_tensor w,x,y;w.type=GGML_TYPE_MXFP8;w.ne[0]=1280;w.ne[1]=32768;std::strcpy(w.name,"blk.20.attn_q_b.weight");
 x.type=y.type=GGML_TYPE_F32;y.op=GGML_OP_MUL_MAT;y.src[0]=&w;y.src[1]=&x;
 x.ne[0]=1280;x.ne[1]=3;x.nb[1]=1284*4;x.nb[2]=x.nb[3]=x.nb[1]*3;
 y.ne[0]=32768;y.ne[1]=3;y.nb[1]=32768*4;y.nb[2]=y.nb[3]=y.nb[1]*3;
 std::vector<float>a(1284*3,-999),b(32768*3);for(int q=0;q<3;++q)for(int k=0;k<1280;++k)a[q*1284+k]=float(q*1280+k);
 for(size_t i=0;i<b.size();++i)b[i]=float(i);x.data=a.data();y.data=b.data();
 ggml_cuda_ds41_dense_capture(ctx,&y);assert(!std::filesystem::exists(root/"layer20_q_b_q3"));
 std::ofstream(root/"arm");ggml_cuda_ds41_dense_capture(ctx,&y);
 auto d=root/"layer20_q_b_q3";assert(std::filesystem::exists(d/"metadata.json"));
 std::ifstream f(d/"input.f32",std::ios::binary);std::vector<float> read(1280*3);f.read((char*)read.data(),read.size()*4);for(size_t i=0;i<read.size();++i)assert(read[i]==float(i));
 a[0]=123456;ggml_cuda_ds41_dense_capture(ctx,&y);std::ifstream again(d/"input.f32",std::ios::binary);float first=-1;again.read((char*)&first,4);assert(first==0);
 std::strcpy(w.name,"blk.20.indexer.attn_q_b.weight");ggml_cuda_ds41_dense_capture(ctx,&y);assert(std::distance(std::filesystem::directory_iterator(root),std::filesystem::directory_iterator{})==2);
 std::strcpy(w.name,"blk.39.attn_q_b.weight");x.ne[1]=6;ggml_cuda_ds41_dense_capture(ctx,&y);assert(!std::filesystem::exists(root/"layer39_q_b_q6"));
 ggml_tensor base=w,parent=w;std::strcpy(base.name,"blk.39.attn_q_b.weight");base.view_src=nullptr;
 parent.view_src=&base;parent.view_offs=32;w.view_src=&parent;w.view_offs=16;x.ne[1]=2;
 ggml_cuda_ds41_dense_capture(ctx,&y);std::ifstream meta(root/"layer39_q_b_q2"/"metadata.json");
 std::string text((std::istreambuf_iterator<char>(meta)),{});assert(text.find("\"weight_view_offset\":48")!=std::string::npos);
 // A cycle never resolves to a canonical checkpoint identity.
 w.view_src=&w;w.view_offs=0;x.ne[1]=1;ggml_cuda_ds41_dense_capture(ctx,&y);assert(!std::filesystem::exists(root/"layer39_q_b_q1"));
 unsetenv("LUCE_DS41_DENSE_CAPTURE_DIR");std::filesystem::remove_all(root);std::puts("dense capture host PASS");
}
