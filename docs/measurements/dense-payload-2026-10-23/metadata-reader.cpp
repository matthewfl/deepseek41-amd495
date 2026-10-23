#include "gguf.h"
#include "ggml.h"
#include <cstdio>
int main(int argc,char**argv){ggml_context*ctx=nullptr;auto*g=gguf_init_from_file(argv[1],{true,&ctx});if(!g)return 1;for(int64_t i=0;i<gguf_get_n_tensors(g);i++){auto*n=gguf_get_tensor_name(g,i);auto*t=ggml_get_tensor(ctx,n);printf("%s\t%s\t%lld\t%lld\t%lld\t%lld\t%zu\n",n,ggml_type_name(t->type),(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3],ggml_nbytes(t));}ggml_free(ctx);gguf_free(g);}
