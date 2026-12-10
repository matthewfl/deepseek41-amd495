function(ds41_cpu_test name source)
    add_executable(${name} ${source})
    target_compile_features(${name} PRIVATE cxx_std_20)
    # Assertions in existing numerical fixtures must remain enabled in Release.
    target_compile_options(${name} PRIVATE -UNDEBUG)
    target_include_directories(${name} PRIVATE
        runtime/src runtime/src/common runtime/include runtime
        runtime/deps/llama.cpp/ggml/include
        runtime/deps/llama.cpp/ggml/src
        runtime/deps/llama.cpp/ggml/src/ggml-cuda)
    target_link_libraries(${name} PRIVATE ds41_quantization Threads::Threads)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES LABELS cpu TIMEOUT 60)
endfunction()

add_executable(ds41-store-concurrent-test tests/store_concurrent.cpp)
target_link_libraries(ds41-store-concurrent-test PRIVATE ds41_checkpoint)
foreach(test IN ITEMS catalog reader)
    add_test(NAME checkpoint-${test} COMMAND ${Python3_EXECUTABLE}
        -m unittest discover -s tests -p test_${test}.py -v)
    set_tests_properties(checkpoint-${test} PROPERTIES
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 60
        ENVIRONMENT "DS41_PROBE=$<TARGET_FILE:ds41-expert-probe>;DS41_CONCURRENT_TEST=$<TARGET_FILE:ds41-store-concurrent-test>;DS41_TENSOR_PROBE=$<TARGET_FILE:ds41-tensor-probe>")
endforeach()

# Public launch policy, preparation transactions and benchmark accounting use
# the standard library here; confidence-analysis checks also need NumPy.
# First-time model preparation is not executed.
foreach(test IN ITEMS check_cpu_environment record_expert_precision expert_tier_gate server_config qualification_suite kernel_profile preparation vision_preparation qualify_fair_serving qualify_native_cache analyze_cohort_prepare_timing confidence_stream_cpu)
    add_test(NAME python-${test} COMMAND ${Python3_EXECUTABLE}
        -m unittest discover -s tests -p test_${test}.py -v)
    set_tests_properties(python-${test} PROPERTIES
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 60)
endforeach()

ds41_cpu_test(ds41-spec-width-convergence tests/runtime/check_spec_width_convergence.cpp)

ds41_cpu_test(ds41-prefill-generation tests/runtime/check_prefill_generation.cpp)
ds41_cpu_test(ds41-prefill-interval-permit tests/runtime/check_prefill_interval_permit.cpp)
ds41_cpu_test(ds41-prefill-phase-policy tests/runtime/check_prefill_phase_policy.cpp)
ds41_cpu_test(ds41-image-attention-policy tests/runtime/check_image_attention_policy.cpp)
target_sources(ds41-image-attention-policy PRIVATE runtime/src/deepseek4/deepseek4_image_policy.cpp)
ds41_cpu_test(ds41-image-validation tests/runtime/check_image_validation.cpp)
target_sources(ds41-image-validation PRIVATE runtime/src/deepseek4/deepseek4_image_validation.cpp
    runtime/src/common/cpu_embedder.cpp)
ds41_cpu_test(ds41-prefill-cohort-wall-timing tests/runtime/check_prefill_cohort_wall_timing.cpp)
ds41_cpu_test(ds41-ffn-route-capture tests/runtime/check_ffn_route_capture.cpp)
ds41_cpu_test(ds41-resident-graph-lease tests/runtime/check_resident_graph_lease.cpp)

ds41_cpu_test(ds41-official-source-hash tests/runtime/check_official_source_hash.cpp)
target_link_libraries(ds41-official-source-hash PRIVATE ds41_checkpoint)

ds41_cpu_test(ds41-candidate-restart tests/runtime/check_candidate_restart.cpp)

ds41_cpu_test(ds41-completion-prefix tests/runtime/check_completion_prefix.cpp)
ds41_cpu_test(ds41-paged-step-alias tests/runtime/check_paged_step_alias.cpp)
ds41_cpu_test(ds41-expert-churn-policy tests/runtime/check_expert_churn_policy.cpp)
ds41_cpu_test(ds41-cold-pair-queue tests/runtime/check_cold_pair_queue.cpp)
ds41_cpu_test(ds41-pressure-demotion-policy tests/runtime/check_pressure_demotion_policy.cpp)
ds41_cpu_test(ds41-numeric-upload-layout tests/runtime/check_numeric_upload_layout.cpp)

ds41_cpu_test(ds41-paged-gather-upload tests/runtime/check_paged_gather_upload.cpp)

ds41_cpu_test(ds41-dspark-draft-vocab-policy tests/runtime/check_dspark_draft_vocab_policy.cpp)

ds41_cpu_test(ds41-dspark-kernel-defaults tests/runtime/check_dspark_kernel_defaults.cpp)

ds41_cpu_test(ds41-indexer-row-map tests/runtime/check_indexer_row_map.cpp)

ds41_cpu_test(ds41-canonical-expert-file tests/runtime/check_canonical_expert_file.cpp)
ds41_cpu_test(ds41-reserve-only-replacement tests/runtime/check_reserve_only_replacement.cpp)
ds41_cpu_test(ds41-native-replacement-receipt tests/runtime/check_native_replacement_receipt.cpp)
ds41_cpu_test(ds41-baseline-startup-admission tests/runtime/check_baseline_startup_admission.cpp)
ds41_cpu_test(ds41-bulk-ffn tests/runtime/check_bulk_ffn.cpp)
ds41_cpu_test(ds41-packed-profile-graph tests/runtime/check_packed_profile_graph.cpp)
ds41_cpu_test(ds41-fast-expert-demand tests/runtime/check_fast_expert_demand.cpp)
ds41_cpu_test(ds41-binary-vocab tests/runtime/check_binary_vocab.cpp)
ds41_cpu_test(ds41-binary-indexer tests/runtime/check_binary_indexer.cpp)
ds41_cpu_test(ds41-reusable-graph-metadata tests/runtime/check_reusable_graph_metadata.cpp)
target_link_libraries(ds41-reusable-graph-metadata PRIVATE ggml-cpu)
ds41_cpu_test(ds41-dspark-request-progress tests/runtime/check_dspark_request_progress.cpp)
ds41_cpu_test(ds41-dspark-host-scratch tests/runtime/check_dspark_host_scratch.cpp)
ds41_cpu_test(ds41-dspark-startup-metadata tests/runtime/check_dspark_startup_metadata.cpp)
target_link_libraries(ds41-dspark-startup-metadata PRIVATE ggml-cpu)
ds41_cpu_test(ds41-bounded-sampling tests/runtime/check_bounded_sampling.cpp)
target_sources(ds41-bounded-sampling PRIVATE runtime/src/common/sampler.cpp
    runtime/src/common/output_constraint.cpp runtime/src/common/gbnf.cpp)

ds41_cpu_test(ds41-paged-mtp-rollback tests/runtime/check_paged_mtp_rollback.cpp)
target_sources(ds41-paged-mtp-rollback PRIVATE
    runtime/src/deepseek4/deepseek4_paged_mtp.cpp
    runtime/src/deepseek4/deepseek4_paged_prefix.cpp
    runtime/src/common/concurrency/paged_kv_pool.cpp)
target_link_libraries(ds41-paged-mtp-rollback PRIVATE ggml-cpu)

ds41_cpu_test(ds41-paged-prefix-state tests/runtime/check_paged_prefix_state.cpp)
target_sources(ds41-paged-prefix-state PRIVATE runtime/src/deepseek4/deepseek4_paged_prefix.cpp
    runtime/src/deepseek4/deepseek4_prefix_snapshot.cpp
    runtime/src/common/concurrency/paged_kv_pool.cpp
    runtime/src/common/concurrency/seq_slot_manager.cpp)
target_link_libraries(ds41-paged-prefix-state PRIVATE ggml-cpu)

ds41_cpu_test(ds41-prefix-pages tests/runtime/check_prefix_pages.cpp)
target_sources(ds41-prefix-pages PRIVATE runtime/src/common/concurrency/paged_kv_pool.cpp)

ds41_cpu_test(ds41-target-round tests/runtime/check_target_round_reservation.cpp)
target_sources(ds41-target-round PRIVATE
    runtime/src/common/concurrency/seq_slot_manager.cpp
    runtime/src/common/concurrency/paged_kv_pool.cpp)

ds41_cpu_test(ds41-concurrent-slots tests/runtime/check_concurrent_slots.cpp)
ds41_cpu_test(ds41-prefill-cone tests/runtime/check_prefill_cone.cpp)
target_sources(ds41-concurrent-slots PRIVATE
    runtime/src/common/concurrency/seq_slot_manager.cpp
    runtime/src/common/concurrency/paged_kv_pool.cpp)

ds41_cpu_test(ds41-sample-handoff tests/runtime/check_sample_handoff.cpp)

ds41_cpu_test(ds41-http-framing tests/runtime/check_http_framing.cpp)
ds41_cpu_test(ds41-serving-environment tests/runtime/check_serving_environment.cpp)
if(UNIX)
    ds41_cpu_test(ds41-status-subscribers tests/runtime/check_status_subscribers.cpp)
    ds41_cpu_test(ds41-http-transport tests/runtime/check_http_transport.cpp)
    target_sources(ds41-http-transport PRIVATE runtime/src/server/http_transport.cpp)
endif()

ds41_cpu_test(ds41-worker-boundary tests/runtime/check_worker_boundary.cpp)
ds41_cpu_test(ds41-fixed-signature-resource tests/runtime/check_fixed_signature_resource.cpp)

foreach(test IN ITEMS idle_workspace execution_admission pinned_owner_pool expert_demand memory_pressure hot_policy policy_decay focus_policy focus_replacement
        expert_quantizer
        expert_candidate quantizer_arena)
    ds41_cpu_test(ds41-${test} tests/runtime/check_${test}.cpp)
endforeach()
foreach(test IN ITEMS mtp_memory_admission hc_function_weights profile workspace_profile workspace_bank workspace_replay_opaque workspace_immutable
        pinned_storage image_stager_chunks vision_startup_tiers optional_materialization vision_workspace_allowance engram_immutable engram_subbatch
        engram_read_scratch)
    ds41_cpu_test(ds41-${test} tests/runtime/prefill/check_${test}.cpp)
endforeach()
add_test(NAME pressure-sampler COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_pressure.py -v)
set_tests_properties(pressure-sampler PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME pressure-cgroup COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_pressure_cgroup.py -v)
set_tests_properties(pressure-cgroup PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME server-config COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_server_config.py -v)
set_tests_properties(server-config PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME expert-churn-acceptance-harness COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_expert_churn.py -v)
set_tests_properties(expert-churn-acceptance-harness PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME pi-acceptance-harness COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_pi.py -v)
set_tests_properties(pi-acceptance-harness PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME agent-prefill-acceptance-client COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_agent_prefill.py -v)
set_tests_properties(agent-prefill-acceptance-client PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME concurrent-acceptance-client COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_concurrency.py -v)
set_tests_properties(concurrent-acceptance-client PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)
add_test(NAME learning-acceptance-client COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_learning.py -v)
set_tests_properties(learning-acceptance-client PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)

add_test(NAME rollback-qualification COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_rollback.py -v)
set_tests_properties(rollback-qualification PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 30)

add_test(NAME prefill-precision-qualification-client COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_qualify_prefill_precision.py -v)
set_tests_properties(prefill-precision-qualification-client PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)

add_test(NAME http-benchmark COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_benchmark.py -v)
set_tests_properties(http-benchmark PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 20)

add_library(ds41_engram_test_support STATIC
    runtime/src/deepseek4/deepseek4_engram.cpp
    runtime/src/common/platform_io.cpp
    runtime/src/common/platform_io_uring.cpp)
target_include_directories(ds41_engram_test_support PRIVATE runtime/src runtime/include)
target_link_libraries(ds41_engram_test_support PRIVATE ggml-base Threads::Threads)
ds41_cpu_test(ds41-engram-arena-cpu tests/runtime/check_engram_arena.cpp)
target_sources(ds41-engram-arena-cpu PRIVATE runtime/src/deepseek4/deepseek4_engram_apply.cpp)
target_compile_definitions(ds41-engram-arena-cpu PRIVATE DS41_ENGRAM_ARENA_CPU_ONLY=1)
target_include_directories(ds41-engram-arena-cpu PRIVATE runtime/include runtime/deps/llama.cpp/ggml/src)
target_link_libraries(ds41-engram-arena-cpu PRIVATE ds41_engram_test_support ggml-cpu)
ds41_cpu_test(ds41-engram-image-mask tests/runtime/check_engram_image_mask.cpp)
target_sources(ds41-engram-image-mask PRIVATE runtime/src/deepseek4/deepseek4_engram_apply.cpp)
target_link_libraries(ds41-engram-image-mask PRIVATE ds41_engram_test_support ggml-cpu)
foreach(test IN ITEMS engram_immutable engram_subbatch engram_read_scratch)
    target_link_libraries(ds41-${test} PRIVATE ds41_engram_test_support)
endforeach()
# This fixture returns 77 when io_uring is unavailable in the kernel/sandbox.
# Honor that capability result without treating assertions/read errors as skips.
set_tests_properties(ds41-engram_read_scratch PROPERTIES SKIP_RETURN_CODE 77)

find_path(DS41_URING_INCLUDE_DIR liburing.h REQUIRED)
find_library(DS41_URING_LIBRARY uring REQUIRED)
target_include_directories(ds41_engram_test_support PRIVATE ${DS41_URING_INCLUDE_DIR})
target_compile_definitions(ds41_engram_test_support PRIVATE LUCE_HAVE_LIBURING=1)
target_link_libraries(ds41_engram_test_support PRIVATE ${DS41_URING_LIBRARY})

if(DS41_BUILD_SERVER)
    add_executable(ds41-image-codecs tests/runtime/check_image_codecs.cpp)
    target_compile_features(ds41-image-codecs PRIVATE cxx_std_17)
    target_compile_options(ds41-image-codecs PRIVATE -UNDEBUG)
    target_include_directories(ds41-image-codecs PRIVATE runtime/src)
    target_link_libraries(ds41-image-codecs PRIVATE luce_common ds41_lodepng JPEG::JPEG)
    add_test(NAME ds41-image-codecs COMMAND ds41-image-codecs)
    set_tests_properties(ds41-image-codecs PROPERTIES LABELS cpu TIMEOUT 10)
    add_executable(ds41-disk-cache-backpressure tests/runtime/check_disk_cache_backpressure.cpp)
    target_compile_features(ds41-disk-cache-backpressure PRIVATE cxx_std_17)
    target_compile_options(ds41-disk-cache-backpressure PRIVATE -UNDEBUG)
    target_include_directories(ds41-disk-cache-backpressure PRIVATE runtime/src runtime/src/common runtime/src/server
        runtime/deps/llama.cpp/ggml/src runtime/deps/llama.cpp/ggml/src/ggml-cuda)
    target_link_libraries(ds41-disk-cache-backpressure PRIVATE luce_common)
    add_test(NAME ds41-disk-cache-backpressure COMMAND ds41-disk-cache-backpressure)
    set_tests_properties(ds41-disk-cache-backpressure PROPERTIES LABELS cpu TIMEOUT 15)
    add_executable(ds41-prefix-capture-boundary tests/runtime/check_prefix_capture_boundary.cpp runtime/src/server/prefix_cache.cpp)
    target_compile_features(ds41-prefix-capture-boundary PRIVATE cxx_std_17)
    target_compile_options(ds41-prefix-capture-boundary PRIVATE -UNDEBUG)
    target_include_directories(ds41-prefix-capture-boundary PRIVATE runtime/src runtime/src/common runtime/src/server)
    target_link_libraries(ds41-prefix-capture-boundary PRIVATE luce_common)
    add_test(NAME ds41-prefix-capture-boundary COMMAND ds41-prefix-capture-boundary)
    set_tests_properties(ds41-prefix-capture-boundary PROPERTIES LABELS cpu TIMEOUT 10)
    add_executable(ds41-server-options tests/runtime/check_server_options.cpp)
    target_compile_features(ds41-server-options PRIVATE cxx_std_17)
    target_compile_options(ds41-server-options PRIVATE -UNDEBUG)
    target_include_directories(ds41-server-options PRIVATE runtime/src runtime/src/common runtime/src/server)
    target_link_libraries(ds41-server-options PRIVATE luce_common)
    add_test(NAME ds41-server-options COMMAND ds41-server-options)
    set_tests_properties(ds41-server-options PROPERTIES LABELS cpu TIMEOUT 10)
    add_executable(ds41-paged-launch tests/runtime/check_paged_launch.cpp)
    target_compile_features(ds41-paged-launch PRIVATE cxx_std_17)
    target_compile_options(ds41-paged-launch PRIVATE -UNDEBUG)
    target_include_directories(ds41-paged-launch PRIVATE runtime/src runtime/src/common)
    target_link_libraries(ds41-paged-launch PRIVATE luce_common)
    add_test(NAME ds41-paged-launch COMMAND ds41-paged-launch)
    set_tests_properties(ds41-paged-launch PROPERTIES LABELS cpu TIMEOUT 10)
endif()

if(DS41_BUILD_SERVER AND UNIX)
    # Executes real transport, worker and disk-cache code with a model-free
    # backend. Linking the native library does not initialize a GPU.
    add_executable(ds41-mtp-execution-lifetime tests/runtime/check_mtp_execution_lifetime.cpp)
    set_property(TARGET ds41-mtp-execution-lifetime PROPERTY CXX_STANDARD 17)
    target_compile_options(ds41-mtp-execution-lifetime PRIVATE -UNDEBUG)
    # This fixture includes the private numerical implementation. Compile it
    # with the same backend definitions and SDK headers as the real owner.
    target_compile_definitions(ds41-mtp-execution-lifetime PRIVATE
        $<TARGET_PROPERTY:luce_common,COMPILE_DEFINITIONS>)
    target_include_directories(ds41-mtp-execution-lifetime BEFORE PRIVATE runtime/hip_compat)
    target_include_directories(ds41-mtp-execution-lifetime PRIVATE runtime/src runtime/src/common
        runtime/src/deepseek4 runtime/deps/llama.cpp/ggml/src)
    target_link_libraries(ds41-mtp-execution-lifetime PRIVATE luce_common hip::host Threads::Threads)
    add_test(NAME ds41-mtp-execution-lifetime COMMAND ds41-mtp-execution-lifetime)
    set_tests_properties(ds41-mtp-execution-lifetime PROPERTIES LABELS cpu TIMEOUT 30)
    add_executable(ds41-sse-incremental tests/runtime/check_sse_incremental.cpp)
    target_compile_features(ds41-sse-incremental PRIVATE cxx_std_17)
    target_compile_options(ds41-sse-incremental PRIVATE -UNDEBUG)
    target_include_directories(ds41-sse-incremental PRIVATE runtime/src runtime/src/common)
    target_link_libraries(ds41-sse-incremental PRIVATE luce_common Threads::Threads)
    add_test(NAME ds41-sse-incremental COMMAND ds41-sse-incremental)
    set_tests_properties(ds41-sse-incremental PROPERTIES LABELS cpu TIMEOUT 30)
    add_executable(ds41-stager-owner-release tests/runtime/check_stager_owner_release.cpp)
    target_compile_features(ds41-stager-owner-release PRIVATE cxx_std_17)
    target_compile_options(ds41-stager-owner-release PRIVATE -UNDEBUG)
    target_include_directories(ds41-stager-owner-release PRIVATE runtime/src runtime/src/common
        runtime/include runtime/deps/llama.cpp/ggml/src)
    target_link_libraries(ds41-stager-owner-release PRIVATE luce_common Threads::Threads)
    add_test(NAME ds41-stager-owner-release COMMAND ds41-stager-owner-release)
    set_tests_properties(ds41-stager-owner-release PROPERTIES LABELS cpu TIMEOUT 30)
    add_executable(ds41-workspace-readiness tests/runtime/check_workspace_readiness.cpp)
    target_compile_features(ds41-workspace-readiness PRIVATE cxx_std_17)
    target_compile_options(ds41-workspace-readiness PRIVATE -UNDEBUG)
    target_include_directories(ds41-workspace-readiness PRIVATE runtime/src runtime/src/common
        runtime/include runtime/deps/llama.cpp/ggml/src)
    target_link_libraries(ds41-workspace-readiness PRIVATE luce_common Threads::Threads)
    add_test(NAME ds41-workspace-readiness COMMAND ds41-workspace-readiness)
    set_tests_properties(ds41-workspace-readiness PROPERTIES LABELS cpu TIMEOUT 30)
    add_executable(ds41-http-lifecycle tests/runtime/check_http_lifecycle.cpp
        runtime/src/server/http_server.cpp runtime/src/server/prompt_preparer.cpp runtime/src/server/expert_admin.cpp runtime/src/server/scheduler.cpp
        runtime/src/server/model_card.cpp runtime/src/server/prompt_normalize.cpp)
    target_compile_features(ds41-http-lifecycle PRIVATE cxx_std_17)
    target_compile_options(ds41-http-lifecycle PRIVATE -UNDEBUG)
    target_include_directories(ds41-http-lifecycle PRIVATE runtime/src runtime/src/common
        runtime/src/server runtime/include runtime/deps/llama.cpp/common)
    target_link_libraries(ds41-http-lifecycle PRIVATE luce_common Threads::Threads)
    add_test(NAME ds41-http-lifecycle COMMAND ds41-http-lifecycle)
    set_tests_properties(ds41-http-lifecycle PROPERTIES LABELS cpu TIMEOUT 30)
endif()

if(DS41_BUILD_SERVER)
    add_test(NAME native-cli COMMAND ${Python3_EXECUTABLE} -m unittest discover
        -s tests -p test_native_cli.py -v)
    set_tests_properties(native-cli PROPERTIES
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 30
        ENVIRONMENT "DS41_SERVER=$<TARGET_FILE:ds41-server>")
endif()

add_test(NAME checkpoint-preparation COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_preparation.py -v)
set_tests_properties(checkpoint-preparation PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 30
    ENVIRONMENT "DS41_CONVERTER=$<TARGET_FILE:ds41-checkpoint-converter>")

add_test(NAME checkpoint-compression-repair COMMAND ${Python3_EXECUTABLE} -m unittest discover
    -s tests -p test_compression_repair.py -v)
set_tests_properties(checkpoint-compression-repair PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 30)

# The same pure cache planner used by real startup; no GPU or weights needed.
ds41_cpu_test(ds41-gallocr-ownership tests/runtime/check_gallocr_ownership.cpp)
target_link_libraries(ds41-gallocr-ownership PRIVATE ggml-cpu)
ds41_cpu_test(ds41-startup-physical-readmission tests/runtime/check_startup_physical_readmission.cpp)
ds41_cpu_test(ds41-paged-mtp-cohort-journal tests/runtime/check_paged_mtp_cohort_journal.cpp)
ds41_cpu_test(ds41-startup-workspace tests/runtime/check_startup_workspace.cpp)
target_sources(ds41-startup-workspace PRIVATE runtime/src/deepseek4/deepseek4_paged_cache.cpp)
target_compile_definitions(ds41-startup-workspace PRIVATE LUCE_DS4_PLAN_ONLY)

ds41_cpu_test(ds41-expert-rollback tests/runtime/check_expert_rollback.cpp)
ds41_cpu_test(ds41-expert-promotion-policy tests/runtime/check_expert_promotion_policy.cpp)
ds41_cpu_test(ds41-expert-route-frequency tests/runtime/check_expert_route_frequency.cpp)
ds41_cpu_test(ds41-draft-block-policy tests/runtime/check_draft_block_policy.cpp)

ds41_cpu_test(ds41-hilo-policy tests/runtime/check_ds41_hilo_policy.cpp)
ds41_cpu_test(ds41-mxfp8-hilo-admission tests/runtime/check_mxfp8_hilo_admission.cpp)
ds41_cpu_test(ds41-mxfp8-hilo-receipt tests/runtime/check_mxfp8_hilo_receipt.cpp)
target_link_libraries(ds41-mxfp8-hilo-receipt PRIVATE ggml-base)
ds41_cpu_test(ds41-mxfp8-hilo-allocation tests/runtime/check_mxfp8_hilo_allocation.cpp)
target_sources(ds41-mxfp8-hilo-allocation PRIVATE runtime/src/deepseek4/mxfp8_hilo_allocation_proof.cpp)
target_link_libraries(ds41-mxfp8-hilo-allocation PRIVATE ggml-base ggml-cpu)

ds41_cpu_test(ds41-verifier-sizing-pages tests/runtime/check_verifier_sizing_pages.cpp)
target_sources(ds41-verifier-sizing-pages PRIVATE runtime/src/deepseek4/deepseek4_paged_cache.cpp)
target_compile_definitions(ds41-verifier-sizing-pages PRIVATE LUCE_DS4_PLAN_ONLY)

ds41_cpu_test(ds41-paged-mtp-memory tests/runtime/check_paged_mtp_memory.cpp)
target_sources(ds41-paged-mtp-memory PRIVATE runtime/src/deepseek4/deepseek4_paged_cache.cpp)
target_compile_definitions(ds41-paged-mtp-memory PRIVATE LUCE_DS4_PLAN_ONLY)

ds41_cpu_test(ds41-paged-feature-layout tests/runtime/check_paged_feature_layout.cpp)

ds41_cpu_test(ds41-baseline-demand-metrics tests/runtime/check_baseline_demand_metrics.cpp)

ds41_cpu_test(ds41-prefill-arena-guard tests/runtime/check_prefill_arena_guard.cpp)
target_link_libraries(ds41-prefill-arena-guard PRIVATE ggml-cpu)
ds41_cpu_test(ds41-allocator-external-sizing tests/runtime/check_allocator_external_sizing.cpp)
target_link_libraries(ds41-allocator-external-sizing PRIVATE ggml-cpu)
ds41_cpu_test(ds41-adaptive-ffn-graph-sizing tests/runtime/check_adaptive_ffn_graph_sizing.cpp)
target_link_libraries(ds41-adaptive-ffn-graph-sizing PRIVATE ggml-cpu)

if(DS41_BUILD_SERVER AND UNIX)
    # Includes the private shared builder to compare metadata sizing against
    # genuine CPU-buffer allocation of its exact graph. Never executes HIP.
    function(ds41_graph_metadata_test name source)
        add_executable(${name} ${source})
        # Match the production graph translation unit. HIP runtime macros conflict
        # with GCC 16 C++20 <format> when this private builder is included.
        set_target_properties(${name} PROPERTIES CXX_STANDARD 17)
        target_compile_options(${name} PRIVATE -UNDEBUG)
        target_compile_definitions(${name} PRIVATE
            $<TARGET_PROPERTY:luce_common,COMPILE_DEFINITIONS>)
        target_include_directories(${name} BEFORE PRIVATE runtime/hip_compat)
        target_include_directories(${name} PRIVATE runtime/src runtime/src/common
            runtime/src/deepseek4 runtime/deps/llama.cpp/ggml/src)
        target_link_libraries(${name} PRIVATE luce_common hip::host Threads::Threads)
        add_test(NAME ${name} COMMAND ${name})
        set_tests_properties(${name} PROPERTIES LABELS cpu TIMEOUT 45)
    endfunction()
    ds41_graph_metadata_test(ds41-verification-metadata-sizing tests/runtime/check_verification_metadata_sizing.cpp)
    ds41_graph_metadata_test(ds41-dspark-graph-sizing tests/runtime/check_dspark_graph_sizing.cpp)
    ds41_graph_metadata_test(ds41-dspark-head-sizing tests/runtime/check_dspark_head_sizing.cpp)
    ds41_graph_metadata_test(ds41-paged-mtp-cohort tests/runtime/check_paged_mtp_cohort.cpp)
    ds41_graph_metadata_test(ds41-prepared-model-descriptors tests/runtime/check_prepared_model_descriptors.cpp)
    target_link_libraries(ds41-prepared-model-descriptors PRIVATE ds41_checkpoint SQLite3::SQLite3)
    ds41_graph_metadata_test(ds41-dspark-projection-sizing tests/runtime/check_dspark_projection_sizing.cpp)
    ds41_graph_metadata_test(ds41-prefill-metadata-sizing tests/runtime/check_prefill_metadata_sizing.cpp)
    ds41_graph_metadata_test(ds41-prefill-owner-sizing tests/runtime/check_prefill_owners.cpp)
    target_link_libraries(ds41-prefill-owner-sizing PRIVATE ds41_checkpoint SQLite3::SQLite3)
    ds41_graph_metadata_test(ds41-prepared-dspark-descriptors tests/runtime/check_prepared_dspark_descriptors.cpp)
    target_link_libraries(ds41-prepared-dspark-descriptors PRIVATE ds41_checkpoint SQLite3::SQLite3)
endif()

ds41_cpu_test(ds41-graph-backend-capabilities tests/runtime/check_graph_backend_capabilities.cpp)

ds41_cpu_test(ds41-pool-request-sizes tests/runtime/check_pool_request_sizes.cpp)
ds41_cpu_test(ds41-eager-pool-resize tests/runtime/check_eager_pool_resize.cpp)
ds41_cpu_test(ds41-two-region-pool-plan tests/runtime/check_two_region_pool_plan.cpp)
ds41_cpu_test(ds41-graph-kernel-scratch tests/runtime/check_graph_kernel_scratch.cpp)
ds41_cpu_test(ds41-cropped-causal-bounds tests/runtime/check_cropped_causal_bounds.cpp)

ds41_cpu_test(ds41-mtp-kernel-scratch tests/runtime/check_mtp_kernel_scratch.cpp)

ds41_cpu_test(ds41-cpu-roctx tests/runtime/check_cpu_roctx.cpp)

ds41_cpu_test(ds41-output-view-lifetime tests/runtime/check_output_view_lifetime.cpp)
target_link_libraries(ds41-output-view-lifetime PRIVATE ggml ggml-cpu)

ds41_cpu_test(ds41-replay-draft-manifest tests/runtime/check_replay_draft_manifest.cpp)

ds41_cpu_test(ds41-dspark-greedy-accept tests/runtime/check_dspark_greedy_accept.cpp)

ds41_cpu_test(ds41-paged-map-buckets tests/runtime/check_paged_map_buckets.cpp)
target_sources(ds41-paged-map-buckets PRIVATE runtime/src/deepseek4/deepseek4_paged_cache.cpp)
target_compile_definitions(ds41-paged-map-buckets PRIVATE LUCE_DS4_PLAN_ONLY)
ds41_cpu_test(ds41-shared-paged-map-ranges tests/runtime/check_shared_map_ranges.cpp)
target_sources(ds41-shared-paged-map-ranges PRIVATE runtime/src/deepseek4/deepseek4_paged_cache.cpp)
target_compile_definitions(ds41-shared-paged-map-ranges PRIVATE LUCE_DS4_PLAN_ONLY)
ds41_cpu_test(ds41-paged-indexer-mask tests/runtime/check_paged_indexer_mask.cpp)
target_link_libraries(ds41-paged-indexer-mask PRIVATE ggml-cpu)

ds41_cpu_test(ds41-requant-draft-test tests/runtime/check_requant_draft.cpp)
target_link_libraries(ds41-requant-draft-test PRIVATE ggml-base)

# Persistent constructor owner, independent of query/chunk topology.
ds41_cpu_test(ds41-prefill-selection-owner tests/runtime/check_prefill_selection_owner.cpp)
target_link_libraries(ds41-prefill-selection-owner PRIVATE ggml-base ggml-cpu)

# Exact typed-cohort FFN grouping uses declared src5 storage only.
ds41_cpu_test(ds41-grouped_ffn_scratch tests/runtime/check_grouped_ffn_scratch.cpp)

ds41_cpu_test(ds41-completion-status tests/runtime/check_completion_status.cpp)

ds41_cpu_test(ds41-workspace-history-admission tests/runtime/check_workspace_history_admission.cpp)

ds41_cpu_test(ds41-serving-profile tests/runtime/check_serving_profile.cpp)

# Immutable disk KV objects are CPU-only and need neither model nor GPU.
ds41_cpu_test(ds41-disk-kv-block-store tests/runtime/check_disk_kv_block_store.cpp)
target_sources(ds41-disk-kv-block-store PRIVATE runtime/src/server/disk_kv_block_store.cpp)
target_link_libraries(ds41-disk-kv-block-store PRIVATE OpenSSL::Crypto)

ds41_cpu_test(ds41-prefix-token-trie tests/runtime/check_prefix_token_trie.cpp)

ds41_cpu_test(ds41-compiled-grammar-cache tests/runtime/check_compiled_grammar_cache.cpp)
target_sources(ds41-compiled-grammar-cache PRIVATE runtime/src/common/gbnf.cpp)

# This policy test has no codec/GPU dependency; keep iteration standalone.
add_executable(ds41-expert-tier-plan tests/runtime/check_expert_tier_plan.cpp)
target_compile_features(ds41-expert-tier-plan PRIVATE cxx_std_20)
target_compile_options(ds41-expert-tier-plan PRIVATE -UNDEBUG)
target_include_directories(ds41-expert-tier-plan PRIVATE runtime/src)
add_test(NAME ds41-expert-tier-plan COMMAND ds41-expert-tier-plan)
set_tests_properties(ds41-expert-tier-plan PROPERTIES LABELS cpu TIMEOUT 10)

ds41_cpu_test(ds41-pinned-transition-pool tests/runtime/check_pinned_transition_pool.cpp)

ds41_cpu_test(ds41-serial-bulk-histogram tests/runtime/check_serial_bulk_histogram.cpp)

ds41_cpu_test(ds41-exact-route-replay tests/runtime/check_exact_route_replay.cpp)

add_test(NAME python-serial-bulk-histograms COMMAND ${Python3_EXECUTABLE}
    -m unittest discover -s tests -p test_serial_bulk_histograms.py -v)
set_tests_properties(python-serial-bulk-histograms PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" LABELS cpu TIMEOUT 60)
