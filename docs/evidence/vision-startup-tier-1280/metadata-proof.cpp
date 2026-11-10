// Header-only checkpoint descriptors and allocator sizing; no GPU initialization.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/startup_execution_working_set.cpp"
#include <cassert>
int main(int argc,char **argv)try {
    using namespace luce::common;
    if(argc!=4)throw std::invalid_argument("TARGET DRAFT CATALOG");
    setbuf(stdout,nullptr);
    auto draft=PreparedDSparkDescriptors::load(argv[2],argv[3],PlacementBackend::Hip);
    PreparedModelDescriptorRequest r;r.images=true;r.slots=2;r.max_context=73728;
    r.physical_blocks=2*((73728+127)/128);r.capture_layers=draft->drafter().capture_layer_ids;
    r.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
    auto target=PreparedModelDescriptors::load(argv[1],argv[3],r);
    assert(target->weights().layers[0].ffn_gate_bias_vl);
    auto *buft=ggml_backend_cuda_buffer_type(0); // Metadata only; no backend/stream.
    uint64_t previous=0;
    for(int rows:{2048,1280}) {
        const auto e=size_startup_execution_working_set(*target,*draft,buft,rows);
        printf("MTP_IMAGE rows=%d complete=%d floor=%llu vision=%llu pool=%llu prefill_native=%llu prefill_host=%llu prefill_metadata=%llu verifier=%llu reason=%s\n",
            rows,e.complete,(unsigned long long)e.execution_floor,(unsigned long long)e.vision_workspace_bytes,
            (unsigned long long)e.kernel_pool_bytes,(unsigned long long)e.prefill_native,
            (unsigned long long)e.prefill_host,(unsigned long long)e.prefill_metadata,
            (unsigned long long)e.verifier,e.reason.c_str());
        if(!e.complete || e.vision_workspace_bytes!=(uint64_t(3)<<30))return 1;
        if(previous) {assert(e.execution_floor<previous);printf("FLOOR_SAVING bytes=%llu\n",(unsigned long long)(previous-e.execution_floor));}
        previous=e.execution_floor;
    }
    return 0;
}catch(const std::exception &e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
