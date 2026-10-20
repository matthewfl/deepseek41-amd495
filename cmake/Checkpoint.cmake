# Bounded official-checkpoint reader used by catalog/initialization tooling.
add_library(ds41_checkpoint STATIC
    runtime/src/checkpoint/expert_store.cpp)
target_include_directories(ds41_checkpoint PUBLIC runtime/include)
target_link_libraries(ds41_checkpoint PRIVATE SQLite3::SQLite3 OpenSSL::Crypto PUBLIC Threads::Threads)
target_compile_options(ds41_checkpoint PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
if(DS41_SANITIZE)
    target_compile_options(ds41_checkpoint PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(ds41_checkpoint PUBLIC -fsanitize=address,undefined)
endif()
foreach(probe IN ITEMS expert tensor)
    add_executable(ds41-${probe}-probe runtime/src/checkpoint/${probe}_probe.cpp)
    target_link_libraries(ds41-${probe}-probe PRIVATE ds41_checkpoint)
endforeach()
