cmake_minimum_required(VERSION 3.20)
project(ds41_adaptive_runtime LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(SQLite3 REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(Threads REQUIRED)
if(NOT TARGET SQLite3::SQLite3)
  add_library(SQLite3::SQLite3 ALIAS SQLite::SQLite3)
endif()
add_library(ds41_core src/expert_store.cpp src/expert_cache.cpp src/native_formats.cpp)
target_include_directories(ds41_core PUBLIC include)
target_link_libraries(ds41_core PRIVATE SQLite3::SQLite3 OpenSSL::Crypto PUBLIC Threads::Threads)
target_compile_options(ds41_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
add_executable(ds41-expert-probe src/expert_probe.cpp)
target_link_libraries(ds41-expert-probe PRIVATE ds41_core)
enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME suffix-route-positions COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_route_positions.py -v)
set_tests_properties(suffix-route-positions PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)
add_test(NAME suffix-prefill-plan COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_prefill_plan.py -v)
set_tests_properties(suffix-prefill-plan PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)
add_test(NAME calibration-policy COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_calibration_policy.py -v)
set_tests_properties(calibration-policy PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)
add_test(NAME local-refinement-policy COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_refinement.py -v)
set_tests_properties(local-refinement-policy PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)
add_test(NAME local-initial-tier-policy COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_initial_tiers.py -v)
set_tests_properties(local-initial-tier-policy PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME native-promotion-policy COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_promotion.py -v)
set_tests_properties(native-promotion-policy PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME idle-calibration COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_idle.py -v)
set_tests_properties(idle-calibration PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME sample-transactions COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_sample_transactions.py -v)
set_tests_properties(sample-transactions PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)
add_test(NAME request-retention COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_request_retention.py -v)
set_tests_properties(request-retention PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME route-locality COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_locality.py -v)
set_tests_properties(route-locality PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME routing-journal COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_routes.py -v)
set_tests_properties(routing-journal PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME expert-samples COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_samples.py -v)
set_tests_properties(expert-samples PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME native-inference-deadline COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_deadline.py -v)
set_tests_properties(native-inference-deadline PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME native-debugger-launcher COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_native_launcher.py -v)
set_tests_properties(native-debugger-launcher PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 TIMEOUT 60)

add_test(NAME source-verification-proof COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_source_proof.py -v)
set_tests_properties(source-verification-proof PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME compact-release-header COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_compact_gguf.py -v)
set_tests_properties(compact-release-header PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME expert-versions COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_expert_versions.py -v)
set_tests_properties(expert-versions PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME expert-sidecars COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_artifacts.py -v)
set_tests_properties(expert-sidecars PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME pressure-policy COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_pressure.py -v)
set_tests_properties(pressure-policy PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME scheduler COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_scheduler.py -v)
set_tests_properties(scheduler PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 20)

add_test(NAME catalog COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_catalog.py -v)
set_tests_properties(catalog PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_executable(ds41-store-concurrent-test tests/store_concurrent.cpp)
target_link_libraries(ds41-store-concurrent-test PRIVATE ds41_core)
add_test(NAME native-reader COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_reader.py -v)
set_tests_properties(native-reader PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "DS41_PROBE=$<TARGET_FILE:ds41-expert-probe>;DS41_CONCURRENT_TEST=$<TARGET_FILE:ds41-store-concurrent-test>;DS41_TENSOR_PROBE=$<TARGET_FILE:ds41-tensor-probe>")
add_executable(ds41-cache-test tests/expert_cache.cpp)
target_link_libraries(ds41-cache-test PRIVATE ds41_core)
add_test(NAME expert-cache COMMAND ds41-cache-test)
set_tests_properties(expert-cache PROPERTIES TIMEOUT 20)
add_executable(ds41-cache-probe src/cache_probe.cpp)
target_link_libraries(ds41-cache-probe PRIVATE ds41_core)
option(DS41_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(DS41_SANITIZE)
  target_compile_options(ds41_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(ds41_core PUBLIC -fsanitize=address,undefined)
endif()

add_executable(ds41-native-formats-test tests/native_formats.cpp)
target_link_libraries(ds41-native-formats-test PRIVATE ds41_core)
add_test(NAME native-formats COMMAND ds41-native-formats-test)
add_executable(ds41-native-fixture src/native_fixture.cpp)
target_link_libraries(ds41-native-fixture PRIVATE ds41_core)
option(DS41_GPU_PROBES "Build small HIP native-format probes" OFF)
if(DS41_GPU_PROBES)
  find_program(DS41_HIPCC hipcc HINTS /opt/rocm/bin REQUIRED)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-gpu-probe
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/native_probe.hip
      -x none $<TARGET_FILE:ds41_core> -lsqlite3 -lcrypto -pthread
      -o ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-gpu-probe
    DEPENDS ds41_core src/hip/native_probe.hip src/hip/native_kernels.cuh src/hip/probe_util.cuh include/ds41/native_formats.hpp
    VERBATIM)
  add_custom_target(native-gpu-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-gpu-probe)
endif()
add_executable(ds41-swiglu-fixture src/swiglu_fixture.cpp)
target_link_libraries(ds41-swiglu-fixture PRIVATE ds41_core)

if(DS41_GPU_PROBES)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-expert-probe
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/native_expert_probe.hip
      -x none $<TARGET_FILE:ds41_core> -lsqlite3 -lcrypto -pthread
      -o ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-expert-probe
    DEPENDS ds41_core src/hip/native_expert_probe.hip src/hip/native_kernels.cuh src/hip/probe_util.cuh
    VERBATIM)
  add_custom_target(native-expert-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-expert-probe)
endif()

if(DS41_GPU_PROBES)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-device-test
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/native_gpu.hip
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_gpu_lifetime.hip
      -x none $<TARGET_FILE:ds41_core> -lsqlite3 -lcrypto -pthread
      -o ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-device-test
    DEPENDS ds41_core src/hip/native_gpu.hip src/hip/native_kernels.cuh include/ds41/native_gpu.hpp tests/native_gpu_lifetime.hip
    VERBATIM)
  add_custom_target(native-device-test DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-device-test)
endif()

if(DS41_GPU_PROBES)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-fp8-probe
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/native_fp8_probe.hip
      -x none $<TARGET_FILE:ds41_core> -lsqlite3 -lcrypto -pthread
      -o ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-fp8-probe
    DEPENDS ds41_core src/hip/native_fp8_probe.hip src/hip/native_kernels.cuh src/hip/probe_util.cuh
    VERBATIM)
  add_custom_target(native-fp8-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ds41-native-fp8-probe)
endif()

add_executable(ds41-tensor-probe src/tensor_probe.cpp)
target_link_libraries(ds41-tensor-probe PRIVATE ds41_core)

if(DS41_GPU_PROBES)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_native_ffi.so
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151 -fPIC -shared -fvisibility=hidden
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/native_ffi.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_native_ffi.so
    DEPENDS src/hip/native_ffi.hip src/hip/native_kernels.cuh src/hip/mxfp4_q8.cuh
    VERBATIM)
  add_custom_target(native-ffi DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_native_ffi.so)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_integer_fp4.so
    COMMAND ${DS41_HIPCC} -std=c++17 -O3 --offload-arch=gfx1151 -shared -fPIC
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/src/hip
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/integer_fp4.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_integer_fp4.so
    DEPENDS src/hip/integer_fp4.hip src/hip/native_kernels.cuh)
  add_custom_target(integer-fp4 DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_integer_fp4.so)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_wmma_probe.so
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/routed_wmma.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_wmma_probe.so
    DEPENDS src/hip/routed_wmma.hip src/hip/native_kernels.cuh VERBATIM)
  add_custom_target(routed-wmma-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_wmma_probe.so)

  # Isolated research target; never linked into the serving library by default.
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_gate_up_probe.so
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/src/hip
      ${CMAKE_CURRENT_SOURCE_DIR}/experiments/routed_gate_up.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_gate_up_probe.so
    DEPENDS experiments/routed_gate_up.hip src/hip/native_kernels.cuh VERBATIM)
  add_custom_target(routed-gate-up-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_gate_up_probe.so)

  # Small-route-tile research library; does not replace the serving WMMA build.
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_small_tile_probe.so
    COMMAND ${DS41_HIPCC} -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/src/hip
      ${CMAKE_CURRENT_SOURCE_DIR}/experiments/routed_small_tile.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_small_tile_probe.so
    DEPENDS experiments/routed_small_tile.hip src/hip/native_kernels.cuh VERBATIM)
  add_custom_target(routed-small-tile-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_small_tile_probe.so)


  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_gemv_probe.so
    COMMAND ${DS41_HIPCC} -std=c++17 -O3 --offload-arch=gfx1151 -shared -fPIC -fvisibility=hidden
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/routed_gemv.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_gemv_probe.so
    DEPENDS src/hip/routed_gemv.hip VERBATIM)
  add_custom_target(routed-gemv-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_routed_gemv_probe.so)

  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_indexer_score_probe.so
    COMMAND ${DS41_HIPCC} -std=c++17 -O3 --offload-arch=gfx1151 -shared -fPIC -fvisibility=hidden
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/indexer_score.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_indexer_score_probe.so
    DEPENDS src/hip/indexer_score.hip VERBATIM)
  add_custom_target(indexer-score-probe DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_indexer_score_probe.so)

  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_hc_split.so
    COMMAND ${DS41_HIPCC} -std=c++17 -O3 --offload-arch=gfx1151 -shared -fPIC -fvisibility=hidden
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/hc_split.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_hc_split.so
    DEPENDS src/hip/hc_split.hip third_party/gufo/hc4_split_reference.hpp VERBATIM)
  add_custom_target(hc-split DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_hc_split.so)

  find_path(DS41_DLPACK_INCLUDE dlpack.h HINTS
    "${CMAKE_CURRENT_SOURCE_DIR}/../llm-lab/envs/vllm-qwen27/lib/python3.12/site-packages/torch/include/ATen"
    "${CMAKE_CURRENT_SOURCE_DIR}/.venv-reference/lib/python3.12/site-packages/torch/include/ATen")
  if(DS41_DLPACK_INCLUDE)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_mapped_weights.so
      COMMAND ${DS41_HIPCC} -std=c++20 -O2 --offload-arch=gfx1151 -shared -fPIC -fvisibility=hidden
        -I${DS41_DLPACK_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/mapped_weights.hip
        -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_mapped_weights.so
      DEPENDS src/hip/mapped_weights.hip VERBATIM)
    add_custom_target(mapped-weights DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_mapped_weights.so)
  endif()

  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_ordered_hc.so
    COMMAND ${DS41_HIPCC} -std=c++17 -O3 --offload-arch=gfx1151 -shared -fPIC
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/hc_ordered_projection.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_ordered_hc.so
    DEPENDS src/hip/hc_ordered_projection.hip VERBATIM)
  add_custom_target(ordered-hc DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_ordered_hc.so)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libds41_fp8_vector.so
    COMMAND ${DS41_HIPCC} -std=c++17 -O3 --offload-arch=gfx1151 -shared -fPIC
      -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee
      -I${CMAKE_CURRENT_SOURCE_DIR}/src/hip
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/fp8_vector_projection.hip
      -o ${CMAKE_CURRENT_BINARY_DIR}/libds41_fp8_vector.so
    DEPENDS src/hip/fp8_vector_projection.hip src/hip/native_kernels.cuh VERBATIM)
  add_custom_target(fp8-vector DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libds41_fp8_vector.so)
endif()

set_target_properties(ds41_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(ds41_store_ffi SHARED src/store_ffi.cpp)
target_link_libraries(ds41_store_ffi PRIVATE ds41_core)
target_compile_options(ds41_store_ffi PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME store-ffi COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_store_ffi.py -v)
set_tests_properties(store-ffi PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "DS41_STORE_FFI=$<TARGET_FILE:ds41_store_ffi>")

if(DS41_SANITIZE)
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libasan.so
    OUTPUT_VARIABLE DS41_ASAN_LIBRARY OUTPUT_STRIP_TRAILING_WHITESPACE)
  # Python dlopens the instrumented shared library. Preload ASan so it is first;
  # Python interpreter allocations are outside this test's leak accounting.
  set_property(TEST store-ffi APPEND PROPERTY ENVIRONMENT
    "LD_PRELOAD=${DS41_ASAN_LIBRARY}" "ASAN_OPTIONS=detect_leaks=0")
endif()

# Standalone reused ROCmFP2S codec; no ggml execution/runtime dependency.
add_library(ds41_quantize_ffi SHARED src/quantize_ffi.cpp third_party/rocmfpx/rocmfpx.c)
target_include_directories(ds41_quantize_ffi PRIVATE third_party/rocmfpx)
target_link_libraries(ds41_quantize_ffi PRIVATE ds41_core m)
target_compile_options(ds41_quantize_ffi PRIVATE -fno-fast-math -ffp-contract=off)

add_test(NAME expert-quantizer COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p test_quantize.py -v)
set_tests_properties(expert-quantizer PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
 ENVIRONMENT "DS41_QUANTIZE_FFI=$<TARGET_FILE:ds41_quantize_ffi>" TIMEOUT 30)
if(DS41_SANITIZE)
  set_property(TEST expert-quantizer APPEND PROPERTY ENVIRONMENT
    "LD_PRELOAD=${DS41_ASAN_LIBRARY}" "ASAN_OPTIONS=detect_leaks=0")
endif()
