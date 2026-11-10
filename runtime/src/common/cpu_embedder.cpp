// Shared text embedding ownership and row decoding; no model/backend startup.
#include "internal.h"
#include <cstdlib>
#include <thread>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif
namespace luce::common {
// CpuEmbedder destructor + embed() method
CpuEmbedder::~CpuEmbedder() { reset(); }

void CpuEmbedder::reset() {
#if defined(_WIN32)
    if (mmap_addr)                         UnmapViewOfFile(mmap_addr);
    if (mmap_hmap)                         CloseHandle(mmap_hmap);
    if (mmap_hfile != INVALID_HANDLE_VALUE) CloseHandle(mmap_hfile);
#else
    if (locked_addr) ::munlock(locked_addr, locked_len);
    if (mmap_addr) ::munmap(mmap_addr, mmap_len);
    if (mmap_fd >= 0) ::close(mmap_fd);
#endif
    mmap_addr=nullptr;mmap_len=0;locked_addr=nullptr;locked_len=0;
#if defined(_WIN32)
    mmap_hfile=INVALID_HANDLE_VALUE;mmap_hmap=nullptr;
#else
    mmap_fd=-1;
#endif
    std::vector<uint8_t>().swap(tok_embd_owned);
    tok_embd_bytes=nullptr;tok_embd_type=GGML_TYPE_COUNT;
    n_embd=0;n_vocab=0;row_bytes=0;
}

bool CpuEmbedder::embed(const int32_t * ids, int n, float * out_f32) const {
    if (!tok_embd_bytes || tok_embd_type == GGML_TYPE_COUNT) return false;
    const ggml_type_traits * tr = ggml_get_type_traits(tok_embd_type);
    if (!tr || !tr->to_float) return false;
    int workers=1;
    if(n>=512) if(const char * value=std::getenv("LUCE_CPU_EMBED_THREADS")) {
        char * end=nullptr;const long requested=std::strtol(value,&end,10);
        if(!*value || !end || *end || requested<1 || requested>32)return false;
        workers=(int)requested;
    }
    if(workers>1) {
        // Each output row is independent; preserve the exact existing
        // dequantizer and validate every index before launching any worker.
        for(int i=0;i<n;++i)if(ids[i]<0 || ids[i]>=n_vocab)return false;
        const auto part=[&](int worker) {
            const int begin=(int)((int64_t)n*worker/workers);
            const int end=(int)((int64_t)n*(worker+1)/workers);
            for(int i=begin;i<end;++i)
                tr->to_float(tok_embd_bytes+(size_t)ids[i]*row_bytes,
                             out_f32+(size_t)i*n_embd,n_embd);
        };
        std::vector<std::thread> pool;
        try {
            pool.reserve((size_t)workers-1);
            for(int worker=1;worker<workers;++worker)pool.emplace_back(part,worker);
        } catch(...) {
            for(auto & worker:pool)worker.join();
            return false;
        }
        part(0);
        for(auto & worker:pool)worker.join();
        return true;
    }
    for (int i = 0; i < n; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= n_vocab) return false;
        const uint8_t * row = tok_embd_bytes + (size_t)id * row_bytes;
        tr->to_float(row, out_f32 + (size_t)i * n_embd, n_embd);
    }
    return true;
}

} // namespace luce::common
