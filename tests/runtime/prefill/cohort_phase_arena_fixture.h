// Exact maintained builders, metadata only. These endpoint measurements bind
// this tiny fixture's exercised shapes; they do not authorize production.
static void configure_cohort_phase_arena_fixture(DeepSeek4Weights&w,ggml_backend_t backend,int rows,int prefix,
        const DeepSeek4PagedTargetCapturePlan &capture){
    DeepSeek4PrefillOwnerRequest request;request.max_context=131072;request.prefix_tokens=prefix;
    request.maximum_chunk_rows=rows;request.capture=capture;request.retain_diagnostics=false;
    request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
    const auto one=deepseek4_size_prefill_owners(w,ggml_backend_get_default_buffer_type(backend),request);
    size_t packed_peak=0;
    auto lease=std::make_shared<int>(0); // Descriptor lifetime only; never executes.
    for(int width:{6,7,8,rows})for(int count=1;count<=4;++count)for(int layer=0;layer<w.n_layer;++layer){
        auto*external_ctx=ggml_init({65536,nullptr,true});need(external_ctx,"arena fixture externalmetadata");
        const int widths[4]={width,width,width,width};
        auto boundary=define_adaptive_prefill_cohort_boundary(external_ctx,w,widths,4);
        const int64_t stride=2*w.n_expert+sizeof(ds41_sample_tail)/8;
        auto*journals=ggml_new_tensor_2d(external_ctx,GGML_TYPE_I64,stride,4);
        auto*ctx=ggml_init({adaptive_prefill_packed_metadata_bytes,nullptr,true});need(ctx,"arena fixture graphmetadata");
        auto*graph=ggml_new_graph_custom(ctx,adaptive_prefill_packed_graph_nodes,false);
        PackedPrefillFfnSegment segments[4];
        for(int i=0;i<count;++i){segments[i].input=boundary.member_collapsed[i];segments[i].journal=ggml_view_1d(ctx,journals,stride,size_t(i)*stride*8);segments[i].owner=lease;segments[i].request_hash=i+1;}
        (void)deepseek4_define_packed_prefill_ffn(ctx,graph,w,layer,segments,count,lease);
        std::vector<ggml_tensor*>external;
        for(auto*c:{w.ctx,w.routing_ctx,w.adaptive_ctx,external_ctx})if(c)for(auto*t=ggml_get_first_tensor(c);t;t=ggml_get_next_tensor(c,t))external.push_back(t);
        auto*alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));size_t bytes=0;
        ggml_gallocr_reserve_n_size_external(alloc,graph,nullptr,nullptr,external.data(),external.size(),&bytes);
        packed_peak=std::max(packed_peak,bytes);ggml_gallocr_free(alloc);ggml_free(ctx);ggml_free(external_ctx);
    }
    w.admitted_prefill_cohort_packed_arena_bytes=packed_peak;
    w.admitted_prefill_cohort_phase_arena_bytes=std::max(packed_peak,one.peak_shared_phase_arena_bytes);
    printf("CANONICAL_FIXTURE cap%llu packed%zu attention%zu prefix%d rows%d\n",(unsigned long long)w.admitted_prefill_cohort_phase_arena_bytes,packed_peak,one.peak_shared_phase_arena_bytes,prefix,rows);
}
