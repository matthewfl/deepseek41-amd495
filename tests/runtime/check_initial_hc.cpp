#include "deepseek4/prefill_initial_hc.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>
using namespace luce::common;
int main() {
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    ggml_init_params params{2*ggml_tensor_overhead(),nullptr,true};
    auto *context=ggml_init(params);
    // An odd short tail forces the staging partition to rebalance its final
    // two slices. Every value and all four copies must remain bitwise equal.
    constexpr int width=5120, copies=4, rows=4101;
    auto *residual=ggml_new_tensor_2d(context,GGML_TYPE_F32,width*copies,rows);
    auto buffer=ggml_backend_alloc_ctx_tensors(context,backend);
    assert(buffer);
    std::vector<float> embedding(size_t(width)*rows);
    for(size_t i=0;i<embedding.size();++i) embedding[i]=float(int(i%257)-128)*.03125f;
    assert(initialize_prefill_hc(backend,embedding.data(),residual,width,copies,rows));
    std::vector<float> row(width*copies);
    for(int position=0;position<rows;++position) {
        ggml_backend_tensor_get(residual,row.data(),size_t(position)*row.size()*sizeof(float),
                                row.size()*sizeof(float));
        for(int copy=0;copy<copies;++copy)
            assert(std::memcmp(row.data()+copy*width,embedding.data()+size_t(position)*width,
                               size_t(width)*sizeof(float))==0);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    std::cout << "PASS bounded initial HC replication, rebalanced odd tail, bitwise4-copy equality\n";
}
