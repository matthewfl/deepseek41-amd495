cmake_minimum_required(VERSION 3.21)  # 3.21 adds first-class HIP language support (project(LANGUAGES ... HIP))
set(LUCE_GPU_BACKEND "cuda" CACHE STRING "GPU backend to build: cuda or hip")
set_property(CACHE LUCE_GPU_BACKEND PROPERTY STRINGS cuda hip)
option(LUCE_ENABLE_MIXED_CUDA_HIP
    "Primary GPU runtime plus an isolated in-process CUDA/HIP peer (Linux only)"
    OFF)
# Expert-parallel cluster (after maikzz32/lucebox-halo-cluster): one
# ds41-server rank per box, routed experts split across the ranks, one RCCL
# all-reduce per MoE layer over RoCE. The GPU-free cluster sources (config,
# protocol, control channel, placement, decisions) are always compiled; ON
# adds the RCCL communicator.
option(LUCE_CLUSTER "Multi-box RCCL expert-parallel cluster (HIP only)" OFF)
string(TOLOWER "${LUCE_GPU_BACKEND}" LUCE_GPU_BACKEND)
if(LUCE_ENABLE_MIXED_CUDA_HIP)
    # Reject unsupported targets before project() tries to discover both GPU
    # toolchains. Toolchain files define CMAKE_SYSTEM_NAME for cross builds;
    # otherwise the host system is the native target.
    if(CMAKE_SYSTEM_NAME)
        set(_luce_mixed_target_system "${CMAKE_SYSTEM_NAME}")
    else()
        set(_luce_mixed_target_system "${CMAKE_HOST_SYSTEM_NAME}")
    endif()
    if(NOT _luce_mixed_target_system STREQUAL "Linux")
        message(FATAL_ERROR
            "The in-process CUDA+HIP runtime is currently supported on Linux only")
    endif()
    unset(_luce_mixed_target_system)
endif()
# These are internal build-shape switches rather than user-selectable backend
# policy. Reset both on every configure so reusing a build directory after
# changing the primary backend cannot leave the old peer as a module.
set(GGML_CUDA_MODULE OFF CACHE BOOL "Build CUDA as a runtime-loadable module" FORCE)
set(GGML_HIP_MODULE OFF CACHE BOOL "Build HIP as a runtime-loadable module" FORCE)

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    set(LUCE_USER_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    project(luce LANGUAGES C CXX CUDA)
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(LUCE_CUDA_ARCHITECTURES "86" CACHE STRING
            "Secondary CUDA GPU targets, e.g. 86 for RTX 3090")
        set(CMAKE_CUDA_ARCHITECTURES "${LUCE_CUDA_ARCHITECTURES}"
            CACHE STRING "" FORCE)
        project(luce LANGUAGES C CXX HIP CUDA)
    else()
        project(luce LANGUAGES C CXX HIP)
    endif()
else()
    message(FATAL_ERROR "LUCE_GPU_BACKEND must be 'cuda' or 'hip', got '${LUCE_GPU_BACKEND}'")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LUCE_COVERAGE
    "Instrument C and C++ host code for LLVM source-based coverage" OFF)
if(LUCE_COVERAGE)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang" OR
       NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR
            "LUCE_COVERAGE requires Clang for both C and C++ "
            "(configure with -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++)")
    endif()

    file(GLOB _luce_llvm_tool_dirs
        "/usr/lib/llvm-*/bin"
        "/usr/local/opt/llvm*/bin")
    find_program(LUCE_LLVM_COV_EXECUTABLE
        NAMES llvm-cov
        HINTS ${_luce_llvm_tool_dirs}
        REQUIRED)
    find_program(LUCE_LLVM_PROFDATA_EXECUTABLE
        NAMES llvm-profdata
        HINTS ${_luce_llvm_tool_dirs}
        REQUIRED)
    unset(_luce_llvm_tool_dirs)

    # CUDA/HIP device compilation is intentionally excluded: LLVM's
    # source-based coverage records host-side C and C++ execution only.
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-instr-generate>
        $<$<COMPILE_LANGUAGE:C,CXX>:-fcoverage-mapping>)
    add_link_options(
        $<$<LINK_LANGUAGE:C>:-fprofile-instr-generate>
        $<$<LINK_LANGUAGE:CXX>:-fprofile-instr-generate>)
endif()

# MSVC: treat source files as UTF-8 (the codebase contains UTF-8 string
# literals such as  tags). Without this, MSVC defaults to the system
# code page and emits C4819 warnings or garbles multi-byte literals.
# Use a generator expression so /utf-8 is NOT passed to nvcc (which would
# misinterpret the leading slash as a file path).
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
endif()

# The standalone project provides its pinned header-only JSON dependency.
if(NOT TARGET nlohmann_json::nlohmann_json)
    message(FATAL_ERROR "Configure from the ds41-adaptive-runtime repository root")
endif()

# If we do not set this, ggml will output to bin and DLLs will not load
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# ROCm root for HIP and mixed CUDA+HIP builds (rpath + header discovery).
if(LUCE_GPU_BACKEND STREQUAL "hip" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    if(DEFINED ROCM_PATH)
        set(_luce_rocm_root "${ROCM_PATH}")
    elseif(DEFINED ENV{ROCM_PATH})
        set(_luce_rocm_root "$ENV{ROCM_PATH}")
    elseif(EXISTS "/opt/rocm")
        set(_luce_rocm_root "/opt/rocm")
    else()
        set(_luce_rocm_root "")
    endif()
endif()
# Bake portable rpath into all executables so bundled ggml backend libs / libggml-base
# are found regardless of LD_LIBRARY_PATH or stale /usr/local/lib (closes #31).
set(CMAKE_INSTALL_RPATH "$ORIGIN/deps/llama.cpp/ggml/src;$ORIGIN/deps/llama.cpp/ggml/src/ggml-cuda;$ORIGIN/deps/llama.cpp/ggml/src/ggml-hip;$ORIGIN/../deps/llama.cpp/ggml/src;$ORIGIN/../deps/llama.cpp/ggml/src/ggml-cuda;$ORIGIN/../deps/llama.cpp/ggml/src/ggml-hip")
if((LUCE_GPU_BACKEND STREQUAL "hip" OR
    LUCE_ENABLE_MIXED_CUDA_HIP) AND _luce_rocm_root)
    list(APPEND CMAKE_BUILD_RPATH "${_luce_rocm_root}/lib" "${_luce_rocm_root}/lib64")
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_RPATH};${_luce_rocm_root}/lib;${_luce_rocm_root}/lib64")
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ─── ggml (vendored from llama.cpp) ──────────────────────────────────
#
# We use only ggml from the vendored llama.cpp snapshot. The PFlash drafter
# is loaded via our own custom Qwen3.5-0.8B forward
# (src/pflash/qwen35_loader.cpp + src/qwen35/qwen35_target_graph.cpp)
# rather than libllama, so libllama is not built.
#
# No BLAS, no Metal, no Vulkan, no examples/tests/tools.

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    if(LUCE_CLUSTER)
        message(FATAL_ERROR "LUCE_CLUSTER requires LUCE_GPU_BACKEND=hip (RCCL)")
    endif()
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(GGML_HIP ON CACHE BOOL "" FORCE)
        set(GGML_HIP_RCCL OFF CACHE BOOL "" FORCE)
        # Keep CUDA/CPU linked normally so every existing code path is
        # unchanged. Build only HIP as an RTLD_LOCAL module: both GPU
        # implementations use the historical ggml_backend_cuda_* symbol
        # family and therefore cannot safely share the global symbol scope.
        set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
        set(GGML_HIP_MODULE ON CACHE BOOL
            "Build HIP as an isolated runtime-loadable backend" FORCE)
        # The peer module must link to a shared ggml core. Keep this as a
        # scoped build requirement; do not overwrite the user's cached
        # BUILD_SHARED_LIBS choice for later non-mixed reconfiguration.
        set(LUCE_MIXED_GGML_SHARED ON)
        set(LUCE_GGML_BACKEND_TARGET ggml-cuda)
        set(LUCE_HIP_ARCHITECTURES "" CACHE STRING
            "Secondary HIP GPU targets, e.g. gfx1151")
    else()
        set(GGML_HIP OFF CACHE BOOL "" FORCE)
        set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
        set(LUCE_GGML_BACKEND_TARGET ggml-cuda)
    endif()
    set(GGML_CUDA_GRAPHS ON CACHE BOOL "Enable CUDA graphs for AR-decode replay (lucebox)" FORCE)
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
        set(GGML_CUDA_MODULE ON CACHE BOOL
            "Build CUDA as an isolated runtime-loadable backend" FORCE)
        set(LUCE_MIXED_GGML_SHARED ON)
    else()
        set(GGML_CUDA OFF CACHE BOOL "" FORCE)
        set(GGML_CUDA_MODULE OFF CACHE BOOL "" FORCE)
    endif()
    set(GGML_HIP  ON  CACHE BOOL "" FORCE)
    if(LUCE_CLUSTER)
        set(GGML_HIP_RCCL ON CACHE BOOL "" FORCE)
    else()
        set(GGML_HIP_RCCL OFF CACHE BOOL "" FORCE)
    endif()
    set(GGML_HIP_GRAPHS OFF CACHE BOOL "Enable HIP graph replay (held off: first-capture quality variance, see experiment log E30/T12)")
    set(LUCE_GGML_BACKEND_TARGET ggml-hip)
    set(LUCE_HIP_ARCHITECTURES "" CACHE STRING "HIP GPU targets, e.g. gfx906;gfx1100")
    set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
    if(LUCE_HIP_ARCHITECTURES AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "${LUCE_HIP_ARCHITECTURES}" CACHE STRING "" FORCE)
    endif()
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(GGML_CUDA_GRAPHS ON CACHE BOOL
            "Enable CUDA graphs in the secondary CUDA backend" FORCE)
    endif()
endif()
set(GGML_METAL        OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN       OFF CACHE BOOL "" FORCE)
set(GGML_BLAS         OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL       OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/CMakeLists.txt")
    message(FATAL_ERROR
        "Vendored ggml sources missing at deps/llama.cpp/ggml. "
        "Restore them from the repository checkout.")
endif()
# Asymmetric KV-quant (Q4_0 K with Q8_0 V etc) needs all fattn quant pairs.
# Build time grows ~3x. Set LUCE_FA_ALL_QUANTS=OFF if you only run
# the spec_prefill demo (target_gen path uses standard quant pairs).
option(LUCE_FA_ALL_QUANTS "Compile ggml-cuda fattn kernels for all KV-quant pairs" ON)
set(GGML_CUDA_FA_ALL_QUANTS ${LUCE_FA_ALL_QUANTS} CACHE BOOL "" FORCE)

# rocWMMA fattn kernel on HIP builds (RDNA3/RDNA4, requires rocWMMA >= 2.0
# for RDNA4). Off by default: keeps the existing dispatch surface unchanged.
option(GGML_HIP_ROCWMMA_FATTN "Build the rocWMMA flash-attention kernel for HIP" OFF)

# Some third-party qtype-107 GGUFs encode one affine (scale, offset) pair per
# 32-weight block instead of the original two-scale layout. This is a wire
# format choice, so keep it explicit and build-wide.
option(LUCE_ROCMFP2_AFFINE
    "Interpret qtype-107 ROCmFP2 blocks as affine code*scale-offset weights"
    OFF)
if(LUCE_ROCMFP2_AFFINE)
    add_compile_definitions(ROCMFP2_AFFINE=1)
endif()

# Ranks exchange this build identity in the control-channel Hello and refuse
# to form a cluster from different binaries.
if(LUCE_CLUSTER)
    add_compile_definitions(LUCE_CLUSTER=1 LUCE_CLUSTER_RCCL=1)
    find_package(Git QUIET)
    set(_luce_build_sha "unknown")
    if(GIT_FOUND)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} describe --always --dirty --tags
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            OUTPUT_VARIABLE _luce_build_sha_out
            RESULT_VARIABLE _luce_build_sha_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_luce_build_sha_rc EQUAL 0 AND _luce_build_sha_out)
            set(_luce_build_sha "${_luce_build_sha_out}")
        endif()
        unset(_luce_build_sha_out)
        unset(_luce_build_sha_rc)
    endif()
    add_compile_definitions(LUCE_BUILD_SHA="${_luce_build_sha}")
    message(STATUS "luce cluster: LUCE_CLUSTER=ON (build sha ${_luce_build_sha})")
    unset(_luce_build_sha)
endif()

# HIP Phase 2 — opt-in rocWMMA flashprefill kernels (Strix Halo / gfx1151).
# Default OFF (Phase 1 = ggml q8 fallback). Set ON for the 1.7-2.7× compress
# speedup at 8K-32K context. Requires rocwmma headers installed under
# ${ROCM_PATH}/include (e.g. `sudo apt install rocwmma`).
option(LUCE_HIP_SM80_EQUIV
    "HIP: build the rocWMMA flashprefill kernels (Phase 2). Requires rocwmma."
    OFF)

# Resolve the CUDA architecture list up-front so downstream logic (notably
# the consumer-Blackwell ggml workaround below) can inspect the actual arches
# nvcc will compile for. HIP builds resolve their own GPU architecture list
# (defaulting to gfx1151 / Strix Halo) and pass it through to the HIP
# toolchain and ggml backend.
if(LUCE_GPU_BACKEND STREQUAL "cuda")
    # Pascal (60–62) lacks tensor-core WMMA support and is excluded by default.
    # Volta/Turing (70/75) support F16 WMMA (m16n8k16); Ampere (86)+ supports
    # BF16 WMMA (m16n16k16). Add Pascal via -DLUCE_USER_CUDA_ARCHITECTURES
    # if needed (scalar fallback kernels compile for sm_60–69).
    # Blackwell consumer (120) and Thor
    # (110 on CUDA 13+) added when nvcc supports them. DGX Spark /
    # GB10 is compute capability 12.1 (121), added at CUDA 12.9+.
    if(LUCE_USER_CUDA_ARCHITECTURES)
        set(_luce_archs "${LUCE_USER_CUDA_ARCHITECTURES}")
    else()
        # WMMA (warp matrix multiply) requires sm_70+. Pascal (60–62) lacks
        # tensor cores and is excluded from the default arch list. Volta/Turing
        # (70/75) support F16 WMMA; Ampere (86)+ supports BF16 WMMA.
        set(_luce_archs "70;75;86")
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
            list(APPEND _luce_archs "120")
        endif()
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
            list(APPEND _luce_archs "110")
        endif()
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
            list(APPEND _luce_archs "121")
        endif()
    endif()
    # Keep the vendored ggml-cuda build aligned with the resolved dflash arch list.
    # Otherwise ggml may inherit CMake's compiler-default arch (for example sm_52),
    # which triggers massive first-request PTX JIT on newer GPUs even though
    # luce_common itself is compiled for the intended arch set.
    set(CMAKE_CUDA_ARCHITECTURES "${_luce_archs}" CACHE STRING "" FORCE)
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        if(LUCE_HIP_ARCHITECTURES)
            set(_luce_mixed_hip_archs "${LUCE_HIP_ARCHITECTURES}")
        elseif(AMDGPU_TARGETS)
            set(_luce_mixed_hip_archs "${AMDGPU_TARGETS}")
        else()
            set(_luce_mixed_hip_archs "gfx1151")
        endif()
        set(CMAKE_HIP_ARCHITECTURES "${_luce_mixed_hip_archs}" CACHE STRING "" FORCE)
    endif()
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    # User override precedence: -DLUCE_HIP_ARCHITECTURES → -DAMDGPU_TARGETS
    # → gfx1151 default (Strix Halo).
    if(LUCE_HIP_ARCHITECTURES)
        set(_luce_archs "${LUCE_HIP_ARCHITECTURES}")
    elseif(AMDGPU_TARGETS)
        set(_luce_archs "${AMDGPU_TARGETS}")
    else()
        set(_luce_archs "gfx1151")
    endif()
    # Make sure the HIP language picks up the resolved arch list.
    set(CMAKE_HIP_ARCHITECTURES "${_luce_archs}" CACHE STRING "" FORCE)
else()
    set(_luce_archs "")
endif()

# Consumer Blackwell workaround: skip sm_120→sm_120a replacement and FP4
# mmq kernels that can trigger illegal-instruction faults on consumer chips.
# Auto-enable only for SM 12.0. GB10 is SM 12.1 and must retain its native FP4
# path. Set LUCE_USE_BLACKWELL_CONSUMER_FIX=ON to force this behavior for
# a custom consumer architecture list.
option(LUCE_USE_BLACKWELL_CONSUMER_FIX
    "Enable ggml consumer-Blackwell workaround (skip sm_120→sm_120a, exclude FP4 mmq kernels)" OFF)
if(LUCE_USE_BLACKWELL_CONSUMER_FIX)
    set(_luce_is_consumer_blackwell ON)
endif()

if(LUCE_GPU_BACKEND STREQUAL "cuda" AND NOT DEFINED _luce_is_consumer_blackwell)
    set(_luce_is_consumer_blackwell OFF)
    # Iterate the resolved luce_common arch list, not raw CMAKE_CUDA_ARCHITECTURES,
    # which is empty on the default path (the project supplies its own list above).
    foreach(_arch IN LISTS _luce_archs)
        string(REGEX REPLACE "[^0-9]" "" _luce_arch_num "${_arch}")
        if(_luce_arch_num STREQUAL "120")
            set(_luce_is_consumer_blackwell ON)
            break()
        endif()
    endforeach()
endif()

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    # Keep auto-detection out of the cache so it is recomputed when a persistent
    # build directory changes architecture. Remove values auto-cached by older
    # dflash versions, while preserving ggml's own operator-facing cache option.
    if(DEFINED CACHE{GGML_CUDA_BLACKWELL_CONSUMER})
        get_property(_luce_blackwell_cache_help CACHE
            GGML_CUDA_BLACKWELL_CONSUMER PROPERTY HELPSTRING)
        if(_luce_blackwell_cache_help STREQUAL
               "Skip sm_12X→sm_12Xa for consumer Blackwell (no FP4)" OR
           _luce_blackwell_cache_help STREQUAL
               "Skip sm_120→sm_120a for consumer Blackwell (no FP4)")
            unset(GGML_CUDA_BLACKWELL_CONSUMER CACHE)
        endif()
        unset(_luce_blackwell_cache_help)
    endif()

    # The public dflash override takes precedence when enabled. Otherwise an
    # operator-provided ggml value is honored, and only an undefined value is
    # filled from architecture auto-detection.
    if(LUCE_USE_BLACKWELL_CONSUMER_FIX OR
       NOT DEFINED GGML_CUDA_BLACKWELL_CONSUMER)
        set(GGML_CUDA_BLACKWELL_CONSUMER ${_luce_is_consumer_blackwell})
    endif()
    # Record the resolved state for CI without changing ggml's operator-facing
    # cache option.
    set(LUCE_EFFECTIVE_BLACKWELL_CONSUMER
        ${GGML_CUDA_BLACKWELL_CONSUMER} CACHE INTERNAL
        "Resolved consumer-Blackwell workaround state" FORCE)
endif()

if(WIN32)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Static ggml on Windows (internal CUDA symbols not dllexported)" FORCE)
endif()

if(WIN32 AND NOT CMAKE_ASM_COMPILER)
    set(CMAKE_ASM_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "" FORCE)
endif()

# Resolve GPU runtime packages before creating the ggml targets so their build
# rpaths include non-system toolkit installations. This matters when a peer
# module is loaded with dlopen and cannot inherit link-time search paths from
# the primary executable.
if(LUCE_GPU_BACKEND STREQUAL "cuda" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    find_package(CUDAToolkit REQUIRED)
    if(UNIX AND CUDAToolkit_LIBRARY_DIR)
        list(APPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
        list(APPEND CMAKE_INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    endif()
endif()
# Use only the ggml subtree of llama.cpp (skip libllama). Mixed builds need a
# shared ggml core for the isolated peer module, but that requirement belongs
# only to this sub-build. Restoring the previous value prevents a reused build
# directory from silently changing ordinary builds after mixed mode is turned
# off.
if(LUCE_MIXED_GGML_SHARED)
    set(_luce_build_shared_libs_was_defined OFF)
    if(DEFINED BUILD_SHARED_LIBS)
        set(_luce_build_shared_libs_was_defined ON)
        set(_luce_saved_build_shared_libs "${BUILD_SHARED_LIBS}")
    endif()
    set(BUILD_SHARED_LIBS ON)
endif()
add_subdirectory(deps/llama.cpp/ggml EXCLUDE_FROM_ALL)

option(LUCE_DS4_MIX_CONVERTER
    "Build the CPU-only DeepSeek-V4 safetensors to MIX GGUF converter" ON)
# The Docker build contexts do not copy server/tools.
if(LUCE_DS4_MIX_CONVERTER AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ds4_mix_converter/ds4_mix_converter.cpp")
    add_executable(ds4_mix_converter
        tools/ds4_mix_converter/ds4_mix_converter.cpp)
    target_include_directories(ds4_mix_converter PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfp4)
    target_link_libraries(ds4_mix_converter PRIVATE
        ggml-base nlohmann_json::nlohmann_json)
    if(UNIX)
        target_link_libraries(ds4_mix_converter PRIVATE m)
    endif()
endif()

if(LUCE_MIXED_GGML_SHARED)
    if(_luce_build_shared_libs_was_defined)
        set(BUILD_SHARED_LIBS "${_luce_saved_build_shared_libs}")
    else()
        unset(BUILD_SHARED_LIBS)
    endif()
    unset(_luce_saved_build_shared_libs)
    unset(_luce_build_shared_libs_was_defined)
endif()

if(LUCE_GPU_BACKEND STREQUAL "hip" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    # The vendored ggml HIP shim still uses a few CUDA spellings that are not
    # mapped in this upstream snapshot. Keep the compatibility layer in this
    # repo so the build stays reproducible from a clean checkout.
    target_compile_definitions(ggml-hip PRIVATE
        cublasSgemmStridedBatched=hipblasSgemmStridedBatched
        cudaStreamCaptureStatus=hipStreamCaptureStatus
        cudaStreamCaptureStatusNone=hipStreamCaptureStatusNone
        cudaStreamIsCapturing=hipStreamIsCapturing
    )
    target_include_directories(ggml-hip BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/hip_compat)
    # HIP's clang driver otherwise finds Ubuntu's older libamdhip64 before the
    # configured ROCm runtime when it expands --hip-link.
    get_filename_component(_luce_hip_runtime_dir "${hip_DIR}/../.." ABSOLUTE)
    add_link_options("-L${_luce_hip_runtime_dir}")

    # The DS4 indexer has its own rocWMMA fast path, independent of the
    # optional flash-attention implementations below. Make local header-only
    # installations discoverable without changing every HIP translation unit.
    find_path(LUCE_DS4_ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp
        HINTS "${_luce_rocm_root}/include" /opt/rocm/include)
    if(LUCE_DS4_ROCWMMA_INCLUDE_DIR AND
       EXISTS "${LUCE_DS4_ROCWMMA_INCLUDE_DIR}/rocwmma/rocwmma-version.hpp")
        file(STRINGS "${LUCE_DS4_ROCWMMA_INCLUDE_DIR}/rocwmma/rocwmma-version.hpp"
            _luce_ds4_wmma_major_line
            REGEX "^#define[ \t]+ROCWMMA_VERSION_MAJOR[ \t]+[0-9]+")
        string(REGEX MATCH "[0-9]+$" _luce_ds4_wmma_major "${_luce_ds4_wmma_major_line}")
        if(_luce_ds4_wmma_major AND _luce_ds4_wmma_major GREATER_EQUAL 2)
            set_property(SOURCE
                "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda/ds4-indexer.cu"
                TARGET_DIRECTORY ggml-hip APPEND PROPERTY INCLUDE_DIRECTORIES
                "${LUCE_DS4_ROCWMMA_INCLUDE_DIR}")
            message(STATUS "luce: DS4 indexer rocWMMA ${_luce_ds4_wmma_major}.x headers: ${LUCE_DS4_ROCWMMA_INCLUDE_DIR}")
        else()
            message(STATUS "luce: DS4 indexer needs rocWMMA >= 2; retaining scalar fallback")
        endif()
    else()
        message(STATUS "luce: DS4 indexer uses scalar fallback (set LUCE_DS4_ROCWMMA_INCLUDE_DIR for rocWMMA >= 2)")
    endif()

    if(GGML_HIP_ROCWMMA_FATTN)
        # rocWMMA >= 2.0 makes the RDNA4 WMMA operand layouts usable through
        # the library API. Off by default: the flag switches every fattn
        # dispatch below head 256 on RDNA3/RDNA4, so it is a build-level
        # numerical surface change, not a runtime toggle.
        find_path(GGML_HIP_ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp
            HINTS "${_luce_rocm_root}/include" /opt/rocm/include
            NO_DEFAULT_PATH)
        if(NOT GGML_HIP_ROCWMMA_INCLUDE_DIR)
            message(FATAL_ERROR
                "GGML_HIP_ROCWMMA_FATTN=ON but rocwmma/rocwmma.hpp not found. "
                "Install rocwmma (e.g. `sudo apt install rocwmma` on Debian/Ubuntu).")
        endif()
        target_compile_definitions(ggml-hip PRIVATE GGML_HIP_ROCWMMA_FATTN)
        target_include_directories(ggml-hip PRIVATE ${GGML_HIP_ROCWMMA_INCLUDE_DIR})
    endif()
endif()

if(LUCE_ENABLE_MIXED_CUDA_HIP)
    # CUDA and HIP are compiled from the same ggml-cuda implementation and
    # therefore share C++ typeinfo, vtable, template, and data-symbol names.
    # Bind every definition in the secondary module locally: limiting this to
    # functions still permits the primary runtime's pool/vtable state to
    # interpose and hand an allocation to the wrong vendor kernel.
    if(LUCE_GPU_BACKEND STREQUAL "cuda")
        target_link_options(ggml-hip PRIVATE "LINKER:-Bsymbolic")
    else()
        target_link_options(ggml-cuda PRIVATE "LINKER:-Bsymbolic")
    endif()
endif()

if(LUCE_GPU_BACKEND STREQUAL "hip" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    # The ggml HIP subdirectory establishes ROCm's package search roots.
    find_package(hip REQUIRED)
endif()

# ─── luce_common static library ──────────────────────────────────────

set(LUCE_SRC_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/draft
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35moe
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bailingmoe3
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen4exp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/laguna
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen3
    ${CMAKE_CURRENT_SOURCE_DIR}/src/pflash
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gemma4
    ${CMAKE_CURRENT_SOURCE_DIR}/src/deepseek4
    ${CMAKE_CURRENT_SOURCE_DIR}/src/server
)

add_library(luce_common STATIC
    src/errors.cpp
    src/qwen35/gguf_target_loader.cpp
    src/qwen35/qwen35_target_graph.cpp
    src/qwen35/qwen35_roctx.cpp
    src/bailingmoe3/bailingmoe3_loader.cpp
    src/bailingmoe3/bailingmoe3_graph.cpp
    src/bailingmoe3/bailingmoe3_backend.cpp
    src/qwen4exp/qwen4exp_loader.cpp
    src/qwen4exp/qwen4exp_cache.cpp
    src/qwen4exp/qwen4exp_graph.cpp
    src/qwen4exp/qwen4exp_seq_engine.cpp
    src/qwen4exp/qwen4exp_backend.cpp
    src/draft/draft_gguf_loader.cpp
    src/draft/draft_safetensors_loader.cpp
    src/draft/draft_graph.cpp
    src/pflash/anchor_scan.cpp
    src/pflash/pflash_selection.cpp
    src/pflash/pflash_fold.cpp
    src/pflash/pflash_request_probe.cpp
    src/pflash/pflash_request_stage2.cpp
    src/pflash/pflash_query_candidates.cpp
    src/pflash/pflash_scoring_resume.cpp
    src/pflash/pflash_session_offload.cpp
    src/pflash/pflash_ident_query.cpp
    src/pflash/pflash_drafter.cpp
    src/pflash/pflash_compress.cpp
    src/pflash/qwen35_drafter.cpp
    src/pflash/qwen35_loader.cpp
    src/pflash/kvflash_drafter_scorer.cpp
    src/qwen3/qwen3_loader.cpp
    src/qwen3/qwen3_backend.cpp
    src/qwen3/qwen3_daemon.cpp
    src/gemma4/gemma4_loader.cpp
    src/gemma4/gemma4_graph.cpp
    src/gemma4/gemma4_backend.cpp
    src/gemma4/gemma4_daemon.cpp
    src/gemma4/gemma4_dflash_target.cpp
    src/gemma4/gemma4_layer_split_adapter.cpp
    # DeepSeek V4 Flash target arch (and V4.1 Flash)
    src/deepseek4/deepseek4_loader.cpp
    src/deepseek4/deepseek4_graph.cpp
    src/deepseek4/deepseek4_candidates.cpp
    src/deepseek4/deepseek4_engram.cpp
    src/deepseek4/deepseek4_engram_apply.cpp
    src/deepseek4/deepseek4_snapshot.cpp
    src/deepseek4/deepseek4_roctx.cpp
    src/deepseek4/deepseek4_paged_cache.cpp
    src/deepseek4/adaptive_prefill_stager.cpp
    src/deepseek4/deepseek4_seq_engine.cpp
    src/deepseek4/deepseek4_backend.cpp
    src/deepseek4/sequence_quality_owner.cpp
    src/deepseek4/deepseek4_daemon.cpp
    src/deepseek4/deepseek4_layer_split_adapter.cpp
    src/deepseek4/deepseek4_target_shard_ipc_daemon.cpp
    src/deepseek4/deepseek4_dspark.cpp
    src/deepseek4/deepseek4_dspark_spec.cpp
    src/deepseek4/deepseek4_cluster.cpp
    src/deepseek4/deepseek4_vision.cpp
    src/common/gpu_page_pool.cpp
    src/common/host_stream_flag.cpp
    src/common/vision/image_decode.cpp
    src/common/vision/image_resize.cpp
    src/common/vision/mmproj_file.cpp
    src/deepseek4/deepseek4_vision_preprocess.cpp
    src/deepseek4/deepseek4_image_prompt.cpp
    src/deepseek4/deepseek4_image_assembly.cpp
    src/deepseek4/deepseek4_image_admission.cpp
    src/deepseek4/deepseek4_image_policy.cpp
    src/server/image_input.cpp
    src/flashprefill_q8.cpp
    src/kv_cache.cpp
    src/kv_quant.cpp
    src/delta_net_chunked.cpp
    src/delta_net_specla.cpp
    # Laguna-XS.2 (Poolside) target arch
    src/laguna/laguna_target_loader.cpp
    src/laguna/laguna_target_graph.cpp
    src/laguna/laguna_daemon.cpp
    src/laguna/laguna_backend.cpp
    src/laguna/laguna_layer_split_adapter.cpp
    src/laguna/laguna_dflash_target.cpp
    src/common/backend_ipc.cpp
    src/common/dynamic_backend.cpp
    src/common/domino_head.cpp
    src/common/dspark_head.cpp
    src/common/dflash2_head.cpp
    src/common/dflash2_batch.cpp
    src/common/target_shard_ipc.cpp
    src/common/target_shard_ipc_daemon.cpp
    src/common/dflash_feature_ring.cpp
    src/common/dflash_capture.cpp
    src/common/dflash_draft_ipc.cpp
    src/common/dflash_draft_ipc_daemon.cpp
    src/common/pflash_drafter_ipc.cpp
    src/common/dflash_draft_graph.cpp
    src/common/dflash_draft_kv.cpp
    src/common/draft_swa.cpp
    src/common/dflash_spec_decode.cpp
    src/common/concurrency/paged_kv_pool.cpp
    src/common/concurrency/seq_slot_manager.cpp
    src/common/concurrency/paged_kv_offload.cpp
    src/common/layer_split_backend.cpp
    src/common/layer_split_runtime.cpp
    src/qwen35/graph_builders.cpp
    src/qwen35moe/qwen35moe_ffn.cpp
    src/qwen35moe/qwen35moe_backend.cpp
    src/qwen35moe/qwen35moe_daemon.cpp
    src/qwen35moe/qwen35moe_pipelined_decode.cpp
    # ── Common MoE hybrid infrastructure ──
    src/common/moe_hybrid_placement.cpp
    src/common/moe_hybrid_routing_stats.cpp
    src/common/moe_hybrid_storage.cpp
    src/common/spark_corpus.cpp
    src/common/moe_hybrid_ffn_eval.cpp
    src/common/moe_hybrid_expert_cache.cpp
    src/common/platform_io.cpp
    src/common/tensor_file_reader.cpp
    src/common/moe_hybrid_stream.cpp
    src/common/moe_expert_compute.cpp
    src/common/moe_expert_compute_cpu.cpp
    src/common/moe_expert_compute_ipc.cpp
    src/common/moe_hybrid_swap_manager.cpp
    src/common/moe_routing_collector.cpp
    src/qwen35/layer_split_forward.cpp
    src/qwen35/qwen35_target_shard_ipc.cpp
    src/qwen35/qwen35_target_shard_ipc_daemon.cpp
    src/qwen35/layer_split_daemon.cpp
    src/qwen35/qwen35_backend.cpp
    src/qwen35/qwen35_backend_images.cpp
    src/qwen35/qwen35_image_prompt.cpp
    src/qwen35/qwen35_vision.cpp
    src/qwen35/qwen35_tensor_parallel.cpp
    src/qwen35/concurrency/qwen35_seq_engine.cpp
    src/qwen35/qwen35_layer_split_adapter.cpp
    src/qwen35/qwen35_dflash_target.cpp
    src/qwen35/qwen35_layer_split_dflash_target.cpp
    src/qwen35/layer_split_daemon_loop.cpp
    src/qwen35/qwen35_daemon.cpp
    src/common/sampler.cpp
    src/common/gbnf.cpp
    src/common/output_constraint.cpp
    src/common/backend_precision.cpp
    src/common/daemon_loop.cpp
    src/common/gguf_inspect.cpp
    src/common/backend_plan.cpp
    src/common/backend_factory.cpp
    src/common/feature_gate.cpp
    src/placement/placement_config.cpp
    src/placement/device_select.cpp
    # Expert-parallel cluster runtime. GPU-free parts are always compiled;
    # cluster_comm.cpp's RCCL half and fast_reduce.cpp's RDMA half are under
    # LUCE_CLUSTER.
    src/cluster/cluster_config.cpp
    src/cluster/cluster_protocol.cpp
    src/cluster/cluster_control.cpp
    src/cluster/cluster_comm.cpp
    src/cluster/fast_reduce.cpp
    src/cluster/cluster_expert_placement.cpp
    src/cluster/cluster_decision_hooks.cpp
    src/cluster/cluster_head_backend.cpp
    src/cluster/cluster_worker_main.cpp
    src/common/layer_split_utils.cpp
    src/common/ddtree.cpp
    src/common/peer_access.cpp
    src/engine/luce_engine.cpp
    # ── Server components (tokenizer, chat template) ──
    src/server/tokenizer.cpp
    src/server/chat_template.cpp
    src/server/tool_parser.cpp
    src/server/json_schema_grammar.cpp
    src/server/tool_hint.cpp
    src/server/tool_memory.cpp
    src/server/tool_checks.cpp
    src/server/pflash_unified.cpp
    src/server/response_error.cpp
    src/server/sse_emitter.cpp
    src/server/prefix_cache.cpp
    src/server/pin_friendly_prompt.cpp
    src/server/disk_prefix_cache.cpp
    src/server/freeze_history.cpp
    # ── Jinja chat-template engine (vendored under deps/llama.cpp/common/) ──
    # Used by render_chat_template_jinja() to support --chat-template-file
    # in ds41-server. Mirrors llama.cpp's common_chat_template plumbing.
    # unicode.cpp supplies common_parse_utf8_codepoint() used by jinja's
    # value.cpp tojson() and is otherwise self-contained.
    deps/llama.cpp/common/jinja/lexer.cpp
    deps/llama.cpp/common/jinja/parser.cpp
    deps/llama.cpp/common/jinja/runtime.cpp
    deps/llama.cpp/common/jinja/value.cpp
    deps/llama.cpp/common/jinja/string.cpp
    deps/llama.cpp/common/jinja/caps.cpp
    deps/llama.cpp/common/unicode.cpp
)
target_sources(luce_common PRIVATE src/common/platform_io_uring.cpp)
option(LUCE_ENABLE_URING "Enable optional Linux batched positional reads" ON)
if(LUCE_ENABLE_URING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(LUCE_URING QUIET IMPORTED_TARGET liburing>=2.3)
        if(TARGET PkgConfig::LUCE_URING)
            target_link_libraries(luce_common PUBLIC PkgConfig::LUCE_URING)
            target_compile_definitions(luce_common PRIVATE LUCE_HAVE_LIBURING=1)
        endif()
    endif()
endif()

# BSA (Block-Sparse Attention) backs the speculative-prefill drafter scoring
# path. Default ON so prefill is fast out of the box. Turn OFF if you don't
# run the spec-prefill stack or are building without CUDA BF16 WMMA support
# (cutlass BSA kernels need sm_80+; the auto-detect below also disables BSA on
# legacy CUDA arches).
if(NOT DEFINED LUCE_ENABLE_BSA)
    set(LUCE_ENABLE_BSA ON)
endif()
if(LUCE_GPU_BACKEND STREQUAL "hip" AND LUCE_ENABLE_BSA AND NOT LUCE_HIP_SM80_EQUIV)
    message(STATUS
        "BSA on HIP is backed by the rocWMMA sparse-FA kernel (Phase 2). "
        "Build with -DLUCE_HIP_SM80_EQUIV=ON to enable; disabling BSA for this Phase 1 HIP build.")
    set(LUCE_ENABLE_BSA OFF)
endif()

# Apply the arch list to local sources. HIP builds pass CMAKE_HIP_ARCHITECTURES
# through to the HIP toolchain/ggml backend and optionally build rocWMMA kernels.
if(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_sources(luce_common PRIVATE
        src/cuda_cross_device_copy.cpp
        src/deepseek4/deepseek4_hc_cuda.cu)
    set_target_properties(luce_common PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
    list(GET _luce_archs 0 _luce_cuda_min_sm)
    # Strip any trailing 'a' suffix (e.g. "121a" -> "121")
    string(REGEX REPLACE "[^0-9]" "" _luce_cuda_min_sm "${_luce_cuda_min_sm}")
    target_compile_definitions(luce_common PRIVATE
        LUCE_BACKEND_CUDA=1
        LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm}
        LUCE_MIN_SM=${_luce_cuda_min_sm})
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        target_compile_definitions(luce_common PRIVATE
            LUCE_BACKEND_MIXED=1)
    endif()
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    target_sources(luce_common PRIVATE src/deepseek4/deepseek4_hc_cuda.cu)
    set_source_files_properties(src/deepseek4/deepseek4_hc_cuda.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(luce_common PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
    target_compile_definitions(luce_common PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
    if(WIN32)
        target_compile_definitions(luce_common PRIVATE NOMINMAX)
    endif()
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        target_compile_definitions(luce_common PRIVATE
            LUCE_BACKEND_MIXED=1)
    endif()
    # hip_compat shim is needed by ALL luce_common sources (peer_access.cpp,
    # dflash_feature_ring.cpp, flashprefill.cpp), not just the SM80_EQUIV path.
    target_include_directories(luce_common PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
    if(LUCE_CLUSTER)
        # RCCL communicator plus the f32<->bf16 kernels behind
        # allreduce_sum_bf16_compressed.
        find_package(rccl REQUIRED)
        target_sources(luce_common PRIVATE src/cluster/cluster_comm_kernels.cu)
        set_source_files_properties(src/cluster/cluster_comm_kernels.cu PROPERTIES LANGUAGE HIP)
        target_link_libraries(luce_common PUBLIC roc::rccl)
        # Lean decode all-reduce over raw RDMA (stream wait/write flags, no RCCL kernel).
        find_library(LUCE_IBVERBS_LIB ibverbs REQUIRED)
        target_sources(luce_common PRIVATE src/cluster/fast_reduce_kernels.cu)
        set_source_files_properties(src/cluster/fast_reduce_kernels.cu PROPERTIES LANGUAGE HIP)
        target_link_libraries(luce_common PUBLIC ${LUCE_IBVERBS_LIB})
    endif()
endif()

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_link_libraries(luce_common PUBLIC CUDA::cudart)
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    target_link_libraries(luce_common PUBLIC hip::host)
endif()

# FlashPrefill custom kernels.
#   - CUDA sm_80+: BF16 WMMA (m16n16k16) + cp.async — flashprefill_kernels.cu
#   - CUDA sm_70–sm_79 (Volta/Turing): F16 WMMA (m16n8k16), cooperative loads — flashprefill_f16.cu
#   - CUDA sm_60–sm_69 (Pascal): scalar F16, no tensor cores — flashprefill_scalar.cu
#   - HIP Phase 1 (default): ggml q8 fallback, no custom kernels.
#   - HIP Phase 2 (LUCE_HIP_SM80_EQUIV=ON): rocWMMA-native kernels.
# The dispatch in flashprefill.h checks buffer type at runtime:
#   BF16 buffers → bf16 WMMA kernel; F16 buffers → f16 WMMA kernel; else → ggml FA.
if(LUCE_GPU_BACKEND STREQUAL "hip")
    # rms_norm_hip.cu is needed by the HIP chunk-B graph path regardless of SM80_EQUIV.
    target_sources(luce_common PRIVATE src/rms_norm_hip.cu)
    set_source_files_properties(src/rms_norm_hip.cu PROPERTIES LANGUAGE HIP)
    # GPU draft top-K + log-prob kernel (DFlash). The shared body in
    # geometric_draft_topk_cuda.cu compiles unchanged for HIP through the
    # hip_compat <cuda_runtime.h> shim, so it is added directly with LANGUAGE HIP
    # (same shared-.cu pattern as deepseek4_hc_cuda.cu above — no separate HIP
    # translation unit). This makes LUCE_GPU_DRAFT_TOPK a real path on ROCm
    # instead of a no-op, so AMD stops paying the per-step vocab x n_tokens D2H +
    # CPU heap extract. The hip_compat include dir is already on luce_common.
    target_sources(luce_common PRIVATE src/common/geometric_draft_topk_cuda.cu)
    set_source_files_properties(src/common/geometric_draft_topk_cuda.cu
        PROPERTIES LANGUAGE HIP)
    # Fused SpecLA accepted-state commit (one launch for all delta layers).
    target_sources(luce_common PRIVATE src/common/specla_commit_cuda.cu)
    set_source_files_properties(src/common/specla_commit_cuda.cu
        PROPERTIES LANGUAGE HIP)
    # PUBLIC so test consumers (test_dflash / test_draft_topk_cuda) also take the
    # GPU draft top-K path instead of the CPU fallback.
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_DRAFT_TOPK=1)
    if(LUCE_HIP_SM80_EQUIV)
        find_path(LUCE_ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp
            HINTS "${_luce_rocm_root}/include" /opt/rocm/include
            NO_DEFAULT_PATH)
        if(NOT LUCE_ROCWMMA_INCLUDE_DIR)
            message(FATAL_ERROR
                "LUCE_HIP_SM80_EQUIV=ON but rocwmma/rocwmma.hpp not found. "
                "Install rocwmma (e.g. `sudo apt install rocwmma` on Debian/Ubuntu, "
                "or fetch headers from https://github.com/ROCm/rocWMMA), or rebuild "
                "with -DLUCE_HIP_SM80_EQUIV=OFF (uses the slower q8 fallback).")
        endif()
        target_sources(luce_common PRIVATE
            src/flashprefill_kernels.hip.cu
            src/flashprefill_select.cpp
            src/flashprefill.cpp)
        set_source_files_properties(src/flashprefill_kernels.hip.cu
            PROPERTIES LANGUAGE HIP)
        target_include_directories(luce_common PRIVATE
            ${LUCE_ROCWMMA_INCLUDE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_FLASHPREFILL=1
            LUCE_CUDA_MIN_SM=80)
        message(STATUS "luce: HIP Phase 2 - rocWMMA flashprefill kernels enabled")
    else()
        message(STATUS "luce: HIP Phase 1 - ggml q8 fallback for flashprefill")
    endif()
elseif(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_sources(luce_common PRIVATE
        src/flashprefill_select.cpp
        src/flashprefill.cpp
        src/common/geometric_draft_topk_cuda.cu
        src/common/specla_commit_cuda.cu)
    # PUBLIC so consumers (e.g. the test_dflash executable) also see the macro
    # and take the GPU draft top-K path instead of the CPU fallback. Same macro
    # name as the HIP branch above (backend-neutral).
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_DRAFT_TOPK=1)
    # GPU port of the sample_logits chain. Compiled in by default; the path is
    # then opted into at runtime via the LUCE_GPU_SAMPLE env var. Turn the
    # whole thing off at configure time with -DLUCE_GPU_SAMPLER=OFF.
    option(LUCE_GPU_SAMPLER "Build the CUDA sample_logits path" ON)
    if(LUCE_GPU_SAMPLER)
        target_sources(luce_common PRIVATE src/common/geometric_sampler_cuda.cu)
        # PUBLIC so the backends and test executables that call sample_logits()
        # also compile their GPU dispatch branch.
        target_compile_definitions(luce_common PUBLIC LUCE_HAVE_GPU_SAMPLER=1)
    endif()
    # Multi-arch: scan all resolved arches and compile every applicable
    # flashprefill kernel variant.  This lets a single binary run on mixed
    # GPUs (e.g. Volta sm_70 + Pascal sm_61) without "no kernel image" errors.
    set(_luce_has_sm80 OFF)
    set(_luce_has_sm70 OFF)
    set(_luce_has_sm60 OFF)
    foreach(_arch IN LISTS _luce_archs)
        string(REGEX REPLACE "[^0-9]" "" _arch_num "${_arch}")
        if(_arch_num GREATER_EQUAL 80)
            set(_luce_has_sm80 ON)
        endif()
        if(_arch_num GREATER_EQUAL 70 AND _arch_num LESS 80)
            set(_luce_has_sm70 ON)
        endif()
        if(_arch_num GREATER_EQUAL 60 AND _arch_num LESS 70)
            set(_luce_has_sm60 ON)
        endif()
    endforeach()
    # Also honour the single-arch path (min_sm) so non-multi builds keep
    # their existing behaviour when only one tier matches.
    if(_luce_cuda_min_sm GREATER_EQUAL 80)
        set(_luce_has_sm80 ON)
    elseif(_luce_cuda_min_sm GREATER_EQUAL 70)
        set(_luce_has_sm70 ON)
    elseif(_luce_cuda_min_sm GREATER_EQUAL 60)
        set(_luce_has_sm60 ON)
    endif()

    if(_luce_has_sm80)
        target_sources(luce_common PRIVATE
            src/flashprefill_kernels.cu
            src/pflash_ggml_adapter.cpp)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_CUDA_WMMA_FLASHPREFILL=1
            LUCE_HAVE_SM80_FLASHPREFILL=1)
        # BF16 WMMA kernels require sm_80+.  Restrict compilation to those
        # arches so nvcc never instantiates m16n16k16 BF16 WMMA on Volta/Pascal.
        set_source_files_properties(src/flashprefill_kernels.cu PROPERTIES
            CUDA_ARCHITECTURES "80;86;90;100;110;120;121")
    endif()
    if(_luce_has_sm70)
        target_sources(luce_common PRIVATE src/flashprefill_f16.cu)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_CUDA_WMMA_FLASHPREFILL=1
            LUCE_HAVE_VOLTA_FLASHPREFILL=1)
        # F16 WMMA kernels require sm_70+.  Restrict compilation to Volta/Turing
        # so nvcuda::wmma is never instantiated for Pascal (sm_60-69).
        set_source_files_properties(src/flashprefill_f16.cu PROPERTIES
            CUDA_ARCHITECTURES "70;75")
    endif()
    if(_luce_has_sm60)
        target_sources(luce_common PRIVATE src/flashprefill_scalar.cu)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_CUDA_SCALAR_FLASHPREFILL=1
            LUCE_HAVE_PASCAL_FLASHPREFILL=1)
        # Best-effort narrowing for CMake versions/toolchains that honor
        # per-source CUDA_ARCHITECTURES; flashprefill_scalar.cu also keeps
        # its kernels visible in newer arch passes so default fatbinary builds
        # do not end up with host launchers but missing device symbols.
        set_source_files_properties(src/flashprefill_scalar.cu PROPERTIES
            CUDA_ARCHITECTURES "60;61;62")
    endif()
endif()

# BSA needs sm_80+ (FA-2 derived kernel uses BF16 tensor cores). Auto-disable
# on legacy arches with a clear message instead of failing the link.
if(LUCE_GPU_BACKEND STREQUAL "hip" AND LUCE_ENABLE_BSA AND NOT LUCE_HIP_SM80_EQUIV)
    message(WARNING
        "LUCE_ENABLE_BSA=ON requested with LUCE_GPU_BACKEND=hip; "
        "disabling BSA because the bundled implementation is CUDA/CUTLASS-only. "
        "Build with -DLUCE_HIP_SM80_EQUIV=ON to enable the rocWMMA HIP BSA path.")
    set(LUCE_ENABLE_BSA OFF)
endif()
if(LUCE_ENABLE_BSA)
    foreach(_arch IN LISTS _luce_archs)
        if(_arch LESS 80)
            message(WARNING
                "LUCE_ENABLE_BSA=ON requested but CUDA_ARCHITECTURES contains '${_arch}' (<80); "
                "disabling BSA (the spec-prefill path will fall back to the WMMA kernel).")
            set(LUCE_ENABLE_BSA OFF)
            break()
        endif()
    endforeach()
endif()
# BSA on CUDA also requires the Block-Sparse-Attention submodule (with bundled cutlass).
# Existing users who `git pull` without `--recurse-submodules` would otherwise
# hit a missing-header compile error — auto-disable here with a clear message.
if(LUCE_ENABLE_BSA AND LUCE_GPU_BACKEND STREQUAL "cuda" AND NOT EXISTS
   "${CMAKE_CURRENT_SOURCE_DIR}/deps/Block-Sparse-Attention/csrc/cutlass/include/cutlass/numeric_types.h")
    message(WARNING
        "LUCE_ENABLE_BSA=ON requested but the Block-Sparse-Attention submodule "
        "is missing or its bundled cutlass is not initialized. Run "
        "`git submodule update --init --recursive` to enable the BSA spec-prefill "
        "path. Disabling BSA for this build.")
    set(LUCE_ENABLE_BSA OFF)
endif()
if(LUCE_ENABLE_BSA)
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        # HIP BSA: backed by our rocWMMA sparse-FA kernel; no CUTLASS needed.
        target_sources(luce_common PRIVATE src/bsa_launcher_hip.cu)
        set_source_files_properties(src/bsa_launcher_hip.cu PROPERTIES LANGUAGE HIP)
    else()
        target_sources(luce_common PRIVATE src/bsa_fwd_inst.cu src/bsa_launcher.cu)
    endif()
endif()

# CPU maintenance helpers use std::span; keep their loader-facing API C++17.
if(LUCE_GPU_BACKEND STREQUAL "hip")
    set(DS41_MAINTENANCE_SOURCES
        src/deepseek4/expert_maintenance_bridge.cpp
        src/deepseek4/expert_sample_export.cpp)
    target_sources(luce_common PRIVATE ${DS41_MAINTENANCE_SOURCES})
    set_property(SOURCE ${DS41_MAINTENANCE_SOURCES} APPEND PROPERTY COMPILE_OPTIONS -std=c++20)
endif()

target_include_directories(luce_common
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${LUCE_SRC_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
        # Jinja chat-template engine (lexer/parser/runtime/value/string/caps)
        # vendored under llama.cpp/common for --chat-template-file support.
        # nlohmann_json is already linked PUBLIC (used by jinja/value.cpp).
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/common
)
if(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_include_directories(luce_common PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
if(LUCE_ENABLE_BSA)
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        # HIP path: bsa_launcher_hip.cu only needs LUCE_HAVE_BSA + the
        # hip_compat shim (which the Phase 2 block above already adds).
        target_compile_definitions(luce_common PRIVATE LUCE_HAVE_BSA=1)
    else()
        target_include_directories(luce_common PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/bsa_stubs
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/Block-Sparse-Attention/csrc/cutlass/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/Block-Sparse-Attention/csrc/block_sparse_attn/src)
        target_compile_options(luce_common PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        target_compile_definitions(luce_common PRIVATE FLASHATTENTION_DISABLE_DROPOUT FLASH_NAMESPACE=flash LUCE_HAVE_BSA=1)
        # MSVC's <cmath> hides POSIX M_* macros (M_LOG2E etc.) unless _USE_MATH_DEFINES
        # is set before any cmath include. BSA's softmax.h relies on M_LOG2E; define
        # globally on the target so it precedes every TU's first <cmath> include.
        if(WIN32)
            target_compile_definitions(luce_common PRIVATE _USE_MATH_DEFINES)
        endif()
    endif()
endif()

# JPEG and PNG decoders for image input (common/vision/image_decode). They are
# downloaded at build time; an offline or text-only build can turn them off and
# image requests are then refused.
option(LUCE_IMAGE_CODECS "Download and build the JPEG/PNG decoders for image input" ON)
if(LUCE_IMAGE_CODECS)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImageCodecs.cmake")
    install(FILES cmake/ImageCodecs.NOTICES.md
        DESTINATION share/licenses/image-codecs
        RENAME THIRD_PARTY_NOTICES.md)
    install(FILES "${IMAGE_CODEC_JPEG_SOURCE_DIR}/LICENSE.md"
                  "${IMAGE_CODEC_JPEG_SOURCE_DIR}/README.ijg"
        DESTINATION share/licenses/image-codecs/libjpeg-turbo
        OPTIONAL)
    set(_luce_image_codec_libs image_codec_jpeg image_codec_png)
else()
    set(_luce_image_codec_libs)
    target_compile_definitions(luce_common PRIVATE LUCE_NO_IMAGE_CODECS)
endif()

target_link_libraries(luce_common
    PUBLIC
        ggml
        ${LUCE_GGML_BACKEND_TARGET}
        ggml-base
        nlohmann_json::nlohmann_json
    PRIVATE
        ${_luce_image_codec_libs}
        ${CMAKE_DL_LIBS}
)
# OpenMP for parallel MoE expert compute kernel (saturate memory bandwidth).
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(luce_common PRIVATE OpenMP::OpenMP_CXX)
endif()

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
     target_compile_options(luce_common PRIVATE
         $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -Wno-unused-function>
     )
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
     target_compile_options(luce_common PRIVATE
         $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive->
     )
endif()

# PFlash phase-split harness



# ─── Tests (numerics vs oracle) ────────────────────────────────────

# Product and CPU regression targets are defined by the repository root.

if(LUCE_SERVER)

    # ─── ds41-server: native C++ HTTP server ─────────────────────────
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/server/server_main.cpp")
        find_package(CURL QUIET)
        if(NOT CURL_FOUND)
            message(WARNING "CURL not found — building ds41-server without passthrough proxy")
        endif()
        add_executable(ds41-server
            src/server/server_main.cpp
            src/server/http_server.cpp
            src/server/scheduler.cpp
            src/server/model_card.cpp
            src/server/prompt_normalize.cpp
        )
        target_include_directories(ds41-server PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(ds41-server PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
            if(LUCE_ENABLE_MIXED_CUDA_HIP)
                target_compile_definitions(ds41-server PRIVATE
                    LUCE_BACKEND_MIXED=1)
            endif()
        else()
            target_compile_definitions(ds41-server PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
            if(LUCE_ENABLE_MIXED_CUDA_HIP)
                target_compile_definitions(ds41-server PRIVATE
                    LUCE_BACKEND_MIXED=1)
            endif()
        endif()
        if(NOT WIN32)
            target_link_libraries(ds41-server PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} pthread)
        else()
            target_link_libraries(ds41-server PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} ws2_32)
        endif()
        if(CURL_FOUND)
            target_compile_definitions(ds41-server PRIVATE LUCE_HAS_CURL=1)
            target_link_libraries(ds41-server PRIVATE CURL::libcurl)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(ds41-server PRIVATE CUDA::cudart)
        else()
            target_link_libraries(ds41-server PRIVATE hip::host)
        endif()

        # Copy share/status.html next to the binary so it can be found at runtime.
        if(TARGET ds41-server)
            add_custom_command(TARGET ds41-server POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory
                    "$<TARGET_FILE_DIR:ds41-server>/share"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CMAKE_CURRENT_SOURCE_DIR}/share/status.html"
                    "$<TARGET_FILE_DIR:ds41-server>/share/status.html"
                COMMENT "Copying status.html to build/share/"
            )
            install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/share/status.html"
                    DESTINATION share)
            # The ds41-lucebox profile's data files, found next to the binary
            # (build/share, <prefix>/share) like status.html.
            add_custom_command(TARGET ds41-server POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_CURRENT_SOURCE_DIR}/share/deepseek41"
                    "$<TARGET_FILE_DIR:ds41-server>/share/deepseek41"
                COMMENT "Copying share/deepseek41 to build/share/")
            install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/share/deepseek41"
                    DESTINATION share)
        endif()
    endif()

endif()
