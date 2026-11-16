# Optional synthetic fixtures only. Configuration/build never runs them.
add_custom_target(ds41-gpu-tests)
function(ds41_gpu_fixture name source)
    add_executable(${name} ${source})
    add_dependencies(ds41-gpu-tests ${name})
    set_target_properties(${name} PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_ARCHITECTURES gfx1151)
    if(source MATCHES "\\.cu$")
        set_source_files_properties(${source} PROPERTIES LANGUAGE HIP)
    endif()
    target_compile_options(${name} PRIVATE -UNDEBUG)
    target_compile_definitions(${name} PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
    target_include_directories(${name} BEFORE PRIVATE runtime/hip_compat)
    target_include_directories(${name} PRIVATE runtime runtime/include runtime/src
        runtime/src/common runtime/src/deepseek4 runtime/deps/llama.cpp/ggml/src
        runtime/deps/llama.cpp/ggml/src/ggml-cuda)
    target_link_libraries(${name} PRIVATE luce_common ds41_quantization hip::host Threads::Threads)
    add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE}
        "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:${name}>")
    set_tests_properties(${name} PROPERTIES LABELS gpu TIMEOUT 600 SKIP_RETURN_CODE 77)
endfunction()
ds41_gpu_fixture(ds41-gpu-native-replacement-registry tests/runtime/check_native_replacement_registry.cu)
ds41_gpu_fixture(ds41-gpu-process-pin-hip tests/runtime/check_process_pin_hip.cpp)
ds41_gpu_fixture(ds41-gpu-single-tier-catalog tests/runtime/check_single_tier_catalog.cpp)
ds41_gpu_fixture(ds41-gpu-owner-stats-freshness tests/runtime/check_owner_stats_freshness.cpp)
ds41_gpu_fixture(ds41-gpu-admitted-arena tests/runtime/check_admitted_arena.cu)
ds41_gpu_fixture(ds41-gpu-grouped-arena tests/runtime/check_grouped_arena.cu)
ds41_gpu_fixture(ds41-gpu-eager-replay tests/runtime/check_eager_replay.cu)
ds41_gpu_fixture(ds41-gpu-independent-attention-replay tests/runtime/check_independent_attention_replay.cu)
target_compile_definitions(ds41-gpu-independent-attention-replay PRIVATE
    $<TARGET_PROPERTY:ggml-hip,COMPILE_DEFINITIONS>)
ds41_gpu_fixture(ds41-gpu-engram-graph-split tests/runtime/check_engram_graph_split.cu)
# common.cuh contains backend-private conditional class layouts. Match the
# separately compiled backend rather than relying on public link definitions.
target_compile_definitions(ds41-gpu-eager-replay PRIVATE
    $<TARGET_PROPERTY:ggml-hip,COMPILE_DEFINITIONS>)
ds41_gpu_fixture(ds41-gpu-paged-gather-upload tests/runtime/check_paged_gather_upload_gpu.cpp)
ds41_gpu_fixture(ds41-gpu-bulk-ffn tests/runtime/check_bulk_ffn_gpu.cpp)
ds41_gpu_fixture(ds41-gpu-prefill-profile-capture tests/runtime/check_prefill_profile_capture.cpp)
ds41_gpu_fixture(ds41-gpu-mxfp8-cohort-columns tests/runtime/check_mxfp8_cohort_columns.cu)
ds41_gpu_fixture(ds41-gpu-wide-exact-ffn tests/runtime/check_wide_exact_ffn.cu)
ds41_gpu_fixture(ds41-gpu-adaptive-ffn-batch tests/runtime/check_adaptive_ffn_batch.cpp)
ds41_gpu_fixture(ds41-gpu-compact-gate-up tests/runtime/check_compact_gate_up.cu)
ds41_gpu_fixture(ds41-gpu-compact-q2-down tests/runtime/check_compact_q2_down.cu)
ds41_gpu_fixture(ds41-gpu-candidate-native-oracle tests/runtime/check_candidate_native_oracle.cpp)
ds41_gpu_fixture(ds41-gpu-paged-indexer tests/runtime/check_paged_indexer.cpp)
ds41_gpu_fixture(ds41-gpu-paged-history tests/runtime/check_paged_history_gpu.cpp)
ds41_gpu_fixture(ds41-gpu-paged-attention-batch tests/runtime/check_paged_attention_batch.cpp)
ds41_gpu_fixture(ds41-gpu-cropped-prefill-attention tests/runtime/check_cropped_prefill_attention.cpp)
# Precision diagnostic; WMMA q1 requires an explicitly qualified backend build.
ds41_gpu_fixture(ds41-gpu-q1-attention-precision tests/runtime/check_q1_attention_precision.cpp)
target_compile_definitions(ds41-gpu-paged-indexer PRIVATE
    $<TARGET_PROPERTY:luce_common,COMPILE_DEFINITIONS>)
ds41_gpu_fixture(ds41-gpu-dspark-session tests/runtime/check_dspark_session.cpp)
ds41_gpu_fixture(ds41-gpu-draft-shortlist-confidence tests/runtime/check_draft_shortlist_confidence.cpp)
ds41_gpu_fixture(ds41-gpu-paged-dspark-session tests/runtime/check_paged_dspark_session.cpp)
add_test(NAME ds41-gpu-paged-dspark-q4-block3 COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-dspark-session>")
set_tests_properties(ds41-gpu-paged-dspark-q4-block3 PROPERTIES LABELS gpu TIMEOUT 600 SKIP_RETURN_CODE 77
    ENVIRONMENT "DS41_DRAFT_BLOCK_VALIDATION=3;DS41_DRAFT_CONFIDENCE_VALIDATION=1;DS41_DRAFT_QCAP_VALIDATION=4")
# Keep fixed and paired B3/qcap4 serving profiles independently runnable.
add_test(NAME ds41-gpu-paged-dspark-q4-block3-fixed COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-dspark-session>")
set_tests_properties(ds41-gpu-paged-dspark-q4-block3-fixed PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77
    ENVIRONMENT "DS41_DRAFT_BLOCK_VALIDATION=3;DS41_DRAFT_CONFIDENCE_VALIDATION=0;DS41_DRAFT_QCAP_VALIDATION=4")
ds41_gpu_fixture(ds41-gpu-paged-mtp-engine tests/runtime/check_paged_mtp_engine.cpp)
foreach(profile bulk lru lifecycle transition wide wmma completion cohort cohort-sampling cache-pressure phase profiles)
    add_test(NAME ds41-gpu-paged-mtp-engine-${profile} COMMAND ${Python3_EXECUTABLE}
        "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-engine>")
    set_tests_properties(ds41-gpu-paged-mtp-engine-${profile} PROPERTIES LABELS gpu TIMEOUT 600
        SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_ENGINE_FIXTURE_CASE=${profile}")
endforeach()

ds41_gpu_fixture(ds41-gpu-paged-mtp-target tests/runtime/check_paged_mtp_target.cpp)
add_test(NAME ds41-gpu-gathered-profiles COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-gathered-profiles PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_GATHERED_PROFILE_TEST=1")
add_test(NAME ds41-gpu-cohort-resident-replay COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-cohort-resident-replay PROPERTIES LABELS gpu TIMEOUT 120
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_COHORT_GRAPH_TEST=1;DS41_COHORT_REPLAY_TEST=1")

add_test(NAME ds41-gpu-cohort-wide-topology-replay COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-cohort-wide-topology-replay PROPERTIES LABELS gpu TIMEOUT 120
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_COHORT_GRAPH_TEST=1;DS41_COHORT_REPLAY_TEST=1;DS41_COHORT_REPLAY_TOPOLOGY_TEST=1")

add_test(NAME ds41-gpu-paged-mtp-cohort-profiles COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-paged-mtp-cohort-profiles PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_COHORT_GRAPH_TEST=1;DS41_COHORT_PROFILE_TEST=1")
add_test(NAME ds41-gpu-paged-mtp-cohort-graph COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-paged-mtp-cohort-graph PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_COHORT_GRAPH_TEST=1")
add_test(NAME ds41-gpu-independent-paged-attention COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-independent-paged-attention PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_INDEPENDENT_ATTENTION_TEST=1")
add_test(NAME ds41-gpu-synthetic-paged-seed COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-synthetic-paged-seed PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_SYNTHETIC_SEED_TEST=1")
add_test(NAME ds41-gpu-shared-paged-decode COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-shared-paged-decode PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_SHARED_DECODE_TEST=1")
add_test(NAME ds41-gpu-paged-engram-prefix COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-paged-engram-prefix PROPERTIES LABELS gpu TIMEOUT 600 SKIP_RETURN_CODE 77
    ENVIRONMENT "DS41_ENGRAM_PREFIX_TEST=1")
add_test(NAME ds41-gpu-paged-mtp-target-64k COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-paged-mtp-target-64k PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_PAGED_TARGET_64K=1")
ds41_gpu_fixture(ds41-gpu-expert-rollback tests/runtime/check_expert_rollback_gpu.cpp)
set_property(TARGET ds41-gpu-candidate-native-oracle PROPERTY CXX_STANDARD 20)
foreach(test IN ITEMS pool_trim_retry eager_pool_budget pool_host_mapping weights_shutdown dspark_tls_shutdown mxfp8_output mmvq_ragged mtp_native_ops graph_host_mapping mtp_rollback speculation_ffn initial_hc hc_mirrors engram_affine engram_mxfp8 engram_arena expert_demand_graph expert_demand_catalog registry registry_shutdown mixed_graph global_quality registry_coverage
        registry_contention sample_capture compact_registry mmq_expert_pointers)
    if(EXISTS "${PROJECT_SOURCE_DIR}/tests/runtime/check_${test}.cu")
        ds41_gpu_fixture(ds41-gpu-${test} tests/runtime/check_${test}.cu)
    else()
        ds41_gpu_fixture(ds41-gpu-${test} tests/runtime/check_${test}.cpp)
    endif()
endforeach()
# This fixture inspects the backend's internal context/pool. Its layout must
# match private HIP feature definitions (vision fields and graph cache fields).
foreach(test IN ITEMS pool_trim_retry eager_pool_budget admitted-arena grouped-arena)
    target_compile_definitions(ds41-gpu-${test} PRIVATE
        $<TARGET_PROPERTY:ggml-hip,COMPILE_DEFINITIONS>)
endforeach()
foreach(test IN ITEMS engram_read_ahead stager_executor prefill_journal resumable workspace_hc_lifecycle gathered_upload_retention)
    if(EXISTS "${PROJECT_SOURCE_DIR}/tests/runtime/prefill/check_${test}.cu")
        ds41_gpu_fixture(ds41-gpu-${test} tests/runtime/prefill/check_${test}.cu)
    else()
        ds41_gpu_fixture(ds41-gpu-${test} tests/runtime/prefill/check_${test}.cpp)
    endif()
endforeach()

# Candidate restart reuses the production C++20 quantizer interfaces.
set_target_properties(ds41-gpu-compact_registry PROPERTIES CXX_STANDARD 20 HIP_STANDARD 20)

# Exact request receipt must authorize only its own graph allocation geometry.
add_test(NAME ds41-gpu-stager-interval-receipt COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-stager_executor>")
set_tests_properties(ds41-gpu-stager-interval-receipt PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_INTERVAL_RECEIPT_FIXTURE=1")

# Reuse the same random-weight executable with a four-layer pruning geometry.
add_test(NAME ds41-gpu-stager-cone COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-stager_executor>")
set_tests_properties(ds41-gpu-stager-cone PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_CONE_FIXTURE=1")
# Isolate dependency pruning from the dense-Q8 >=512 activation-codec boundary.
add_test(NAME ds41-gpu-stager-cone-large COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-stager_executor>")
set_tests_properties(ds41-gpu-stager-cone-large PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_CONE_FIXTURE=1;DS41_CONE_LARGE=1")

# Explicit, argument-driven diagnostic; never registered as an automatic test.
# GGML discovers this dependency in a child directory; import it in this scope.
find_package(hipblas REQUIRED)
add_executable(ds41-dense-precision-probe runtime/tools/dense_precision_probe/main.cpp bench/dense_static_shadow.cpp)
target_compile_features(ds41-dense-precision-probe PRIVATE cxx_std_17)
target_include_directories(ds41-dense-precision-probe PRIVATE
    runtime/deps/llama.cpp/ggml/src runtime/deps/llama.cpp/ggml/include)
target_link_libraries(ds41-dense-precision-probe PRIVATE luce_common hip::host roc::hipblas)

# Same random-model target, independently registered final-q1 continuation test.
add_test(NAME ds41-gpu-mtp-handoff COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-stager_executor>")
set_tests_properties(ds41-gpu-mtp-handoff PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_MTP_HANDOFF_FIXTURE=1")

ds41_gpu_fixture(ds41-gpu-verification-topology tests/runtime/check_verification_production_topology.cpp)

# Same independent draft graph oracle, using real HIP buffers and size rules.
add_dependencies(ds41-gpu-tests ds41-dspark-graph-sizing)
add_test(NAME ds41-gpu-dspark-graph-sizing COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-dspark-graph-sizing>")
set_tests_properties(ds41-gpu-dspark-graph-sizing PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_DRAFT_SIZING_HIP=1")

add_dependencies(ds41-gpu-tests ds41-dspark-projection-sizing)
add_test(NAME ds41-gpu-dspark-projection-sizing COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-dspark-projection-sizing>")
set_tests_properties(ds41-gpu-dspark-projection-sizing PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_PROJECTION_HIP=1")

# Same phase oracle, real HIP external buffers and allocations, no execution.
add_dependencies(ds41-gpu-tests ds41-prefill-metadata-sizing)
add_test(NAME ds41-gpu-prefill-metadata-sizing COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-prefill-metadata-sizing>")
set_tests_properties(ds41-gpu-prefill-metadata-sizing PROPERTIES LABELS gpu TIMEOUT 90
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_PREFILL_SIZING_HIP=1")
# Header-only topology regression: neither model weights nor GPU kernels.
add_test(NAME ds41-gpu-prefill-vision-text-envelope COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-prefill-metadata-sizing>")
set_tests_properties(ds41-gpu-prefill-vision-text-envelope PROPERTIES LABELS gpu TIMEOUT 30
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_PREFILL_SIZING_HIP=1;DS41_PREFILL_ENVELOPE_TOPOLOGY_ONLY=1")
add_dependencies(ds41-gpu-tests ds41-dspark-head-sizing)
add_test(NAME ds41-gpu-dspark-head-sizing COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-dspark-head-sizing>")
set_tests_properties(ds41-gpu-dspark-head-sizing PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_HEAD_SIZING_HIP=1")

# Actual hipCUB candidate selection versus its payload-free scratch query.
ds41_gpu_fixture(ds41-gpu-top-k-cub-sizing tests/runtime/check_top_k_cub_sizing.cu)
target_compile_definitions(ds41-gpu-top-k-cub-sizing PRIVATE
    $<TARGET_PROPERTY:ggml-hip,COMPILE_DEFINITIONS>)

# Actual metadata reuse through alternating graph widths and native captures.
ds41_gpu_fixture(ds41-gpu-reusable-graph-metadata tests/runtime/check_reusable_graph_metadata_gpu.cpp)

add_test(NAME ds41-gpu-paged-map-buckets COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-paged-mtp-target>")
set_tests_properties(ds41-gpu-paged-map-buckets PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT
    "DS41_PAGED_TARGET_64K=1;DS41_PAGED_MAP_BUCKET_TEST=1;LUCE_DS41_PAGED_MAP_BUCKETS=1;GGML_CUDA_MLA_STREAM_TOPK=1;GGML_CUDA_MLA_STREAM_WMMA=1")
add_test(NAME ds41-gpu-verification-map-bucket-topology COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-verification-topology>")
set_tests_properties(ds41-gpu-verification-map-bucket-topology PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_PAGED_MAP_BUCKET_TEST=1")

# Correctness checks belong to the opt-in GPU test suite, not benchmark builds.
ds41_gpu_fixture(ds41-gpu-static-norm-mirror tests/runtime/check_static_norm_mirror.cpp)
ds41_gpu_fixture(ds41-check-vocab-batched tests/runtime/check_vocab_batched.cpp)

ds41_gpu_fixture(ds41-gpu-compact-tiers tests/runtime/check_compact_tier_ffn.cu)
ds41_gpu_fixture(ds41-gpu-profiled-ffn tests/runtime/check_profiled_ffn.cu)
ds41_gpu_fixture(ds41-gpu-profiled-journal tests/runtime/check_profiled_journal.cu)

# Compact bulk tiles use the same differential fixture with ready IQ1 experts.
add_test(NAME ds41-gpu-bulk-iq1-ffn COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-iq1-ffn PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_IQ1_TEST=1")

add_test(NAME ds41-gpu-bulk-iq1-tail COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-iq1-tail PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_IQ1_TEST=1;DS41_BULK_TAIL_TEST=1")

add_test(NAME ds41-gpu-bulk-profile-banks COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-profile-banks PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_PROFILE_TEST=1")
# Small-shape differential coverage of independent expert addresses. Full-shape
# traffic probes pass 5120 2304 ROWS explicitly; these are not CI timing gates.
add_test(NAME ds41-gpu-bulk-independent-payloads COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-independent-payloads PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_PROFILE_TEST=1;DS41_BULK_INDEPENDENT_PAYLOADS=1")
add_test(NAME ds41-gpu-bulk-profile-tail COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-profile-tail PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_PROFILE_TEST=1;DS41_BULK_TAIL_TEST=1")

add_test(NAME ds41-gpu-bulk-segment-profiles COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-segment-profiles PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_SEGMENT_TEST=1")
add_test(NAME ds41-gpu-bulk-segment-tail COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>")
set_tests_properties(ds41-gpu-bulk-segment-tail PROPERTIES LABELS gpu TIMEOUT 600
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_SEGMENT_TEST=1;DS41_BULK_TAIL_TEST=1")
ds41_gpu_fixture(ds41-gpu-fast-expert-worker tests/runtime/check_fast_expert_worker.cpp)
set_property(TARGET ds41-gpu-fast-expert-worker PROPERTY CXX_STANDARD 20)

ds41_gpu_fixture(ds41-gpu-pinned-transition-storage tests/runtime/check_pinned_transition_storage.cpp)

ds41_gpu_fixture(ds41-gpu-workspace-row-lifecycle tests/runtime/check_workspace_row_lifecycle.cpp)

# Match backend-private context layout in the test-only completed-memo helper.
set_source_files_properties(tests/runtime/workspace_q8_memo_fixture.cu PROPERTIES LANGUAGE HIP)
target_sources(ds41-gpu-workspace-row-lifecycle PRIVATE tests/runtime/workspace_q8_memo_fixture.cu)
target_compile_definitions(ds41-gpu-workspace-row-lifecycle PRIVATE
    $<TARGET_PROPERTY:ggml-hip,COMPILE_DEFINITIONS>)

# Explicit opt-in fixture: real serial BULK_FFN readback, small synthetic weights.
add_test(NAME ds41-gpu-serial-bulk-histogram COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tools/run_gpu_test.py" "$<TARGET_FILE:ds41-gpu-bulk-ffn>" 256 256 64)
set_tests_properties(ds41-gpu-serial-bulk-histogram PROPERTIES LABELS gpu TIMEOUT 60
    SKIP_RETURN_CODE 77 ENVIRONMENT "DS41_BULK_HISTOGRAM_TEST=1")
