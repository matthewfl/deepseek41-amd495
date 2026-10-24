// Model-free current eight-span setter versus existing async setter + one fence.
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/pinned_graph_metadata.h"
#include "common/numeric_upload_layout.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace luce::common;
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, size_t(64) << 20);
    auto provider =
        pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool, bank, size_t(8) << 20, pool);
    assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
    for (int q : {2, 3}) {
        NumericUploadLayout layout;
        layout.keys = 2 * 24 * 256 * q;
        layout.i32 = 5 * 40 * q;
        layout.i64 = 8 * 40 * q;
        layout.gather = q * (65536 + 32768 + 2 * 128);
        const size_t sizes[]{size_t(5120 * q * 4), size_t(q * 32), size_t(q * 4),
                             size_t(q * 4),        layout.i32 * 4, layout.i64 * 8,
                             layout.gather * 4,    layout.keys * 4};
        layout.reader_bytes = sizes[0] + sizes[1] + sizes[2] + sizes[3];
        auto ticket = ggml_backend_cuda_reserve_workspace(
            backend, layout.bytes(), ggml_cuda_workspace_kind::HostGraphBuffer);
        auto owner = PinnedGraphMetadata::create(pool, layout.bytes(), std::move(ticket));
        NumericUploadLayout::Views views;
        layout.bind(owner->data(), &views);
        auto extra = static_cast<unsigned char *>(views.reader);
        unsigned char *sources[]{extra,
                                 extra + sizes[0],
                                 extra + sizes[0] + sizes[1],
                                 extra + sizes[0] + sizes[1] + sizes[2],
                                 reinterpret_cast<unsigned char *>(views.i32.data()),
                                 reinterpret_cast<unsigned char *>(views.i64.data()),
                                 reinterpret_cast<unsigned char *>(views.gather.data()),
                                 reinterpret_cast<unsigned char *>(views.keys.data())};
        auto ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
        assert(ctx);
        ggml_tensor *dest[8];
        size_t total = 0;
        for (int i = 0; i < 8; ++i) {
            dest[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, sizes[i]);
            total += sizes[i];
        }
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buffer);
        auto upload = [&](bool batch) {
            for (int i = 0; i < 8; ++i) {
                if (batch)
                    ggml_backend_tensor_set_async(backend, dest[i], sources[i], 0, sizes[i]);
                else
                    ggml_backend_tensor_set(dest[i], sources[i], 0, sizes[i]);
            }
            if (batch)
                ggml_backend_synchronize(backend);
        };
        auto fill = [&](unsigned seed) {
            for (int i = 0; i < 8; ++i)
                for (size_t j = 0; j < sizes[i]; ++j)
                    sources[i][j] = unsigned((j * 13 + seed * 31 + i * 7) ^ (j >> 8));
        };
        auto validate = [&]() {
            for (int i = 0; i < 8; ++i) {
                std::vector<unsigned char> actual(sizes[i]);
                ggml_backend_tensor_get(dest[i], actual.data(), 0, sizes[i]);
                assert(!std::memcmp(actual.data(), sources[i], sizes[i]));
            }
        };
        std::vector<double> times[2];
        for (int warm = 0; warm < 3; ++warm) {
            fill(warm);
            upload(false);
            upload(true);
        }
        for (int repeat = 0; repeat < 31; ++repeat)
            for (int mode : {repeat % 2, 1 - repeat % 2}) {
                fill(17 + repeat * 2 + mode);
                const auto begin = std::chrono::steady_clock::now();
                upload(mode);
                times[mode].push_back(std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - begin)
                                          .count());
                validate(); // All source storage stays live until completion; mutation only above.
            }
        for (int mode = 0; mode < 2; ++mode) {
            auto &v = times[mode];
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (double x : v)
                sum += x;
            std::printf(
                "{\"q\":%d,\"mode\":\"%s\",\"samples\":31,\"bytes\":%zu,\"median_wall_ms\":%.9f,"
                "\"mean_wall_ms\":%.9f,\"p95_wall_ms\":%.9f,\"exact_all_spans\":true,\"source\":"
                "\"admitted_mlock_NumericUploadLayout_no_extra_registration\"}\n",
                q, mode ? "eight_async_one_sync" : "eight_sync", total, v[15], sum / v.size(),
                v[29]);
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_cuda_trim_pool(backend);
    ggml_backend_free(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
    provider->context_destroyed();
    assert(!bank->snapshot().used);
}
