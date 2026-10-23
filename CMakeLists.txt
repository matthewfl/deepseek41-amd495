cmake_minimum_required(VERSION 3.24)
project(ds41_adaptive_runtime VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(DS41_BUILD_SERVER "Build the AMD495 native HTTP server" ON)
option(DS41_BUILD_TESTS "Build CPU checkpoint, policy and quantization tests" ON)
option(DS41_BUILD_GPU_TESTS "Build optional synthetic GPU correctness fixtures" OFF)
option(DS41_BUILD_BENCHMARKS "Build optional operator benchmark harnesses" OFF)
option(DS41_SANITIZE "Enable host address and undefined-behavior sanitizers" OFF)

find_package(Threads REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
if(NOT TARGET SQLite3::SQLite3)
    add_library(SQLite3::SQLite3 ALIAS SQLite::SQLite3)
endif()
add_library(ds41_json INTERFACE)
target_include_directories(ds41_json INTERFACE third_party/nlohmann/include)
add_library(nlohmann_json::nlohmann_json ALIAS ds41_json)

include(cmake/Checkpoint.cmake)
if(DS41_BUILD_SERVER)
    include(cmake/AMD495.cmake)
    enable_language(HIP)
    add_subdirectory(runtime)
    find_package(hip REQUIRED)

else()
    # The same vendored codecs are used by CPU quantization tests. No GPU is
    # initialized, no model is loaded and no network dependency is downloaded.
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    set(GGML_HIP OFF CACHE BOOL "" FORCE)
    set(GGML_CPU ON CACHE BOOL "" FORCE)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory(runtime/deps/llama.cpp/ggml EXCLUDE_FROM_ALL)
endif()

# Checkpoint preparation is CPU-only, including on hosts without a GPU build.
add_executable(ds41-checkpoint-converter runtime/tools/ds4_mix_converter/ds4_mix_converter.cpp)
set_target_properties(ds41-checkpoint-converter PROPERTIES CXX_STANDARD 17)
target_include_directories(ds41-checkpoint-converter PRIVATE
    runtime/deps/llama.cpp/ggml/include runtime/deps/llama.cpp/ggml/rocmfpx
    runtime/deps/llama.cpp/ggml/rocmfp4)
target_link_libraries(ds41-checkpoint-converter PRIVATE ggml-base ds41_json OpenSSL::Crypto m)

# Optional host ranges are shared by CPU quantization and the serving runtime.
add_library(ds41_roctx STATIC runtime/src/deepseek4/deepseek4_roctx.cpp)
target_compile_features(ds41_roctx PRIVATE cxx_std_17)
target_include_directories(ds41_roctx PUBLIC runtime/src
    PRIVATE runtime/deps/llama.cpp/ggml/include)
if(DS41_BUILD_SERVER)
    target_compile_definitions(ds41_roctx PRIVATE LUCE_BACKEND_HIP=1)
    target_link_libraries(ds41_roctx PRIVATE ggml-hip ${CMAKE_DL_LIBS})
endif()

add_library(ds41_quantization STATIC
    runtime/src/deepseek4/expert_quantizer.cpp
    runtime/src/deepseek4/expert_candidate_eval.cpp
    runtime/src/deepseek4/expert_candidate_store.cpp
    runtime/src/deepseek4/expert_sample_candidate.cpp
    runtime/src/deepseek4/native_quant_reference.cpp)
target_compile_features(ds41_quantization PRIVATE cxx_std_20)
target_include_directories(ds41_quantization PUBLIC
    runtime/src runtime/deps/llama.cpp/ggml/include
    PRIVATE runtime/deps/llama.cpp/ggml/src)
target_link_libraries(ds41_quantization PUBLIC ggml-base ds41_json ds41_roctx)
if(DS41_BUILD_SERVER)
    target_link_libraries(luce_common PRIVATE ds41_quantization ds41_checkpoint)
endif()

if(DS41_BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    include(cmake/Tests.cmake)
endif()

if(DS41_BUILD_GPU_TESTS)
    if(NOT DS41_BUILD_SERVER OR NOT DS41_BUILD_TESTS)
        message(FATAL_ERROR "GPU fixtures require DS41_BUILD_SERVER and DS41_BUILD_TESTS")
    endif()
    include(cmake/GpuTests.cmake)
endif()
if(DS41_BUILD_BENCHMARKS)
    if(NOT DS41_BUILD_SERVER)
        message(FATAL_ERROR "GPU benchmark builds require DS41_BUILD_SERVER")
    endif()
    add_executable(ds41-bench-bulk-tiles bench/bulk_tiles.cpp)
    set_target_properties(ds41-bench-bulk-tiles PROPERTIES CXX_STANDARD 17)
    target_compile_options(ds41-bench-bulk-tiles PRIVATE -UNDEBUG)
    target_compile_definitions(ds41-bench-bulk-tiles PRIVATE __HIP_PLATFORM_AMD__=1)
    target_include_directories(ds41-bench-bulk-tiles PRIVATE
        runtime/deps/llama.cpp/ggml/include runtime/deps/llama.cpp/ggml/src)
    target_link_libraries(ds41-bench-bulk-tiles PRIVATE luce_common hip::host)
    add_executable(ds41-bench-spec-settings bench/spec_settings.cpp)
    set_target_properties(ds41-bench-spec-settings PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-bench-spec-settings PRIVATE runtime/src runtime/src/deepseek4 runtime/src/common)
    target_link_libraries(ds41-bench-spec-settings PRIVATE luce_common hip::host)
    add_executable(ds41-replay-draft tools/replay_draft.cpp)
    set_target_properties(ds41-replay-draft PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-replay-draft PRIVATE runtime/src runtime/src/deepseek4 runtime/src/common)
    target_link_libraries(ds41-replay-draft PRIVATE luce_common hip::host)
    add_executable(ds41-bench-dspark-rope bench/dspark_rope.cpp)
    set_target_properties(ds41-bench-dspark-rope PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-bench-dspark-rope PRIVATE runtime/deps/llama.cpp/ggml/include)
    target_link_libraries(ds41-bench-dspark-rope PRIVATE ggml ggml-hip)
    add_executable(ds41-bench-dspark-fp8-qat bench/dspark_fp8_qat.cpp)
    set_target_properties(ds41-bench-dspark-fp8-qat PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-bench-dspark-fp8-qat PRIVATE runtime/deps/llama.cpp/ggml/include)
    target_link_libraries(ds41-bench-dspark-fp8-qat PRIVATE ggml ggml-hip)
    add_executable(ds41-bench-binary-vocab bench/binary_vocab.cpp)
    set_target_properties(ds41-bench-binary-vocab PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-bench-binary-vocab PRIVATE runtime/deps/llama.cpp/ggml/include runtime/src/deepseek4)
    target_link_libraries(ds41-bench-binary-vocab PRIVATE luce_common ggml ggml-hip)
    add_executable(ds41-bench-bf16-head bench/bf16_head.cpp)
    set_target_properties(ds41-bench-bf16-head PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-bench-bf16-head PRIVATE runtime/deps/llama.cpp/ggml/include)
    target_link_libraries(ds41-bench-bf16-head PRIVATE ggml ggml-hip)
    add_executable(ds41-bench-mixed-ffn bench/mixed_ffn.cpp)
    set_target_properties(ds41-bench-mixed-ffn PROPERTIES CXX_STANDARD 17)
    target_include_directories(ds41-bench-mixed-ffn PRIVATE runtime/deps/llama.cpp/ggml/include)
    target_link_libraries(ds41-bench-mixed-ffn PRIVATE luce_common hip::host)
endif()
