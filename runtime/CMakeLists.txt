# The implementation is built only through the standalone repository root.
# Internal luce:: symbols remain for compatibility with the integrated source.
enable_language(HIP)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_subdirectory(deps/llama.cpp/ggml EXCLUDE_FROM_ALL)
find_package(hip REQUIRED)
find_package(OpenMP REQUIRED)
find_path(DS41_URING_INCLUDE_DIR liburing.h REQUIRED)
find_library(DS41_URING_LIBRARY uring REQUIRED)
get_filename_component(DS41_HIP_LIBRARY_DIR "${hip_DIR}/../.." ABSOLUTE)
add_link_options("-L${DS41_HIP_LIBRARY_DIR}")

# Existing ggml HIP compatibility spellings; no kernel/arithmetic changes.
target_compile_definitions(ggml-hip PRIVATE
    cublasSgemmStridedBatched=hipblasSgemmStridedBatched
    cudaStreamCaptureStatus=hipStreamCaptureStatus
    cudaStreamCaptureStatusNone=hipStreamCaptureStatusNone
    cudaStreamIsCapturing=hipStreamIsCapturing)
target_include_directories(ggml-hip BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/hip_compat")
set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda/ds4-indexer.cu"
    TARGET_DIRECTORY ggml-hip APPEND PROPERTY INCLUDE_DIRECTORIES
    "${PROJECT_SOURCE_DIR}/third_party/rocwmma/include")

include("${PROJECT_SOURCE_DIR}/cmake/RuntimeSources.cmake")
set(DS41_RUNTIME_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/draft"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35moe"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/bailingmoe3"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/laguna"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/pflash"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/deepseek4"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/server")
add_library(luce_common STATIC ${DS41_RUNTIME_SOURCES})
set_target_properties(luce_common PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_ARCHITECTURES gfx1151)
target_include_directories(luce_common BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/hip_compat")
target_include_directories(luce_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE ${DS41_RUNTIME_INCLUDES}
    "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/common"
    "${DS41_URING_INCLUDE_DIR}")
target_compile_definitions(luce_common PUBLIC LUCE_HAVE_DRAFT_TOPK=1 GGML_USE_CUDA GGML_USE_HIP
    PRIVATE LUCE_BACKEND_HIP=1 LUCE_HAVE_LIBURING=1 LUCE_NO_IMAGE_CODECS)
target_compile_options(luce_common PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-Wno-unused-function>)
target_link_libraries(luce_common PUBLIC ggml ggml-hip ggml-base ds41_json
    PRIVATE hip::host Threads::Threads OpenMP::OpenMP_CXX ${DS41_URING_LIBRARY} ${CMAKE_DL_LIBS})
set_source_files_properties(
    src/deepseek4/deepseek4_hc_cuda.cu src/rms_norm_hip.cu
    src/common/geometric_draft_topk_cuda.cu src/common/specla_commit_cuda.cu
    PROPERTIES LANGUAGE HIP)
# Only these bridge implementations need C++20; the owning API stays C++17.
set_property(SOURCE src/deepseek4/expert_maintenance_bridge.cpp src/deepseek4/expert_sample_export.cpp
    APPEND PROPERTY COMPILE_OPTIONS -std=c++20)

add_executable(ds41-server
    src/server/server_main.cpp src/server/http_server.cpp src/server/scheduler.cpp
    src/server/model_card.cpp src/server/prompt_normalize.cpp)
set_target_properties(ds41-server PROPERTIES CXX_STANDARD 17 BUILD_RPATH "${DS41_HIP_LIBRARY_DIR}")
target_include_directories(ds41-server PRIVATE ${DS41_RUNTIME_INCLUDES})
target_compile_definitions(ds41-server PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
target_link_libraries(ds41-server PRIVATE luce_common ggml ggml-hip hip::host Threads::Threads)
find_package(CURL QUIET)
if(CURL_FOUND)
    target_compile_definitions(ds41-server PRIVATE LUCE_HAS_CURL=1)
    target_link_libraries(ds41-server PRIVATE CURL::libcurl)
endif()
add_custom_command(TARGET ds41-server POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ds41-server>/share"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/share/status.html"
        "$<TARGET_FILE_DIR:ds41-server>/share/status.html"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/share/deepseek41"
        "$<TARGET_FILE_DIR:ds41-server>/share/deepseek41")

# Existing converter component; server-owned initialization is not yet wired.
add_executable(ds41-checkpoint-converter tools/ds4_mix_converter/ds4_mix_converter.cpp)
set_target_properties(ds41-checkpoint-converter PROPERTIES CXX_STANDARD 17)
target_include_directories(ds41-checkpoint-converter PRIVATE
    deps/llama.cpp/ggml/include deps/llama.cpp/ggml/rocmfpx deps/llama.cpp/ggml/rocmfp4)
target_link_libraries(ds41-checkpoint-converter PRIVATE ggml-base ds41_json m)
