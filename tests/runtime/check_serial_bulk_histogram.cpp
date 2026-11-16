#include "deepseek4/serial_bulk_histogram.h"
#include <cassert>
using namespace luce::common;
template <class F> void reject(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::runtime_error &) {
        caught = true;
    }
    assert(caught);
}
int main() {
    std::vector<int32_t> b{0, 6, 12, 18, 24, 30, 36};
    std::vector<uint8_t> f{1, 4, 16, 1, 4, 16};
    auto x = validate_serial_bulk_histogram(6, 6, 6, b, f);
    assert(x.total == 36 && x.iq1 == 12 && x.native == 12 && x.iq2 == 12);
    for (int i = 0; i <= 6; ++i)
        b[i] = 8192 * i;
    x = validate_serial_bulk_histogram(8192, 6, 6, b, f);
    assert(x.total == 49152 && x.iq1 == 16384);
    reject([&] { validate_serial_bulk_histogram(8193, 6, 6, b, f); });
    reject([&] {
        auto bad = f;
        bad[0] = 2;
        validate_serial_bulk_histogram(8192, 6, 6, b, bad);
    });
    reject([&] {
        auto bad = b;
        bad[1]++;
        validate_serial_bulk_histogram(8192, 6, 6, bad, f);
    });
    reject([&] {
        auto bad = b;
        bad[2] = bad[1] - 1;
        validate_serial_bulk_histogram(8192, 6, 6, bad, f);
    });
    reject([&] {
        auto bad = b;
        bad.back()--;
        validate_serial_bulk_histogram(8192, 6, 6, bad, f);
    });
    reject([&] { validate_serial_bulk_histogram(8192, 5, 6, b, f); });
    // Actual graph-tail validator, with CPU tensor metadata only. No backend/GPU.
    auto *ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto *producer = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    producer->op = GGML_OP_DS41_BULK_FFN;
    auto *tail = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    tail->op = GGML_OP_VIEW;
    tail->src[0] = producer;
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, tail);
    assert(serial_bulk_histogram_producer(graph) == producer);
    validate_serial_bulk_histogram_tail(graph, producer, 100, 20);
    reject([&] { validate_serial_bulk_histogram_tail(graph, producer, UINTPTR_MAX - 1, 3); });
    tail->data = reinterpret_cast<void *>(119);
    reject([&] { validate_serial_bulk_histogram_tail(graph, producer, 100, 20); });
    tail->data = nullptr;
    tail->op = GGML_OP_ADD;
    reject([&] { serial_bulk_histogram_producer(graph); });
    tail->op = GGML_OP_DS41_BULK_FFN;
    reject([&] { serial_bulk_histogram_producer(graph); });
    tail->op = GGML_OP_DS41_PREFILL_CAPTURE;
    auto *journal = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    journal->data = reinterpret_cast<void *>(104);
    tail->src[4] = journal;
    reject([&] { validate_serial_bulk_histogram_tail(graph, producer, 100, 20); });
    journal->data = reinterpret_cast<void *>(200);
    validate_serial_bulk_histogram_tail(graph, producer, 100, 20);
    journal->data = nullptr;
    ggml_free(ctx);
    unsetenv("LUCE_DS41_SERIAL_BULK_HIST_DIR");
    dump_serial_bulk_histogram(nullptr, nullptr, 0, 0, 0, 0, 0, 0, {});

    SerialBulkHistogramClaims claims;
    assert(!claims.eligible(7, 0, 0, 8192)); // Unselected earlier quanta do not consume the arm.
    for (int layer = 0; layer < 40; ++layer) {
        assert(claims.eligible(7, 8192, layer, 8192));
        claims.commit(layer, 1924, 16000);
        assert(!claims.eligible(7, 8192, layer, 8192));
    }
    assert(!claims.eligible(7, 16384, 0, 8192));
    assert(!claims.eligible(7, 8192, 0, 8192));
    SerialBulkHistogramClaims cancelled;
    assert(cancelled.eligible(17, 0, 0, 0));
    cancelled.commit(0, 1924, 16000);
    assert(!cancelled.eligible(18, 0, 1, 0)); // Slot reuse cannot finish another request's capture.
    assert(!cancelled.eligible(17, 0, 1, 0));
    SerialBulkHistogramClaims failure;
    assert(failure.eligible(7, 0, 0, 0));
    failure.fail();
    assert(!failure.eligible(7, 0, 0, 0));
    SerialBulkHistogramClaims budget;
    assert(budget.eligible(7, 0, 0, 0));
    reject([&] { budget.commit(0, (1u << 20) + 1, 1); });
    reject([&] { budget.commit(0, 1, 65537); });
    budget.commit(0, 1, 1);
    reject([&] { budget.commit(0, 1, 1); });
    SerialBulkHistogramClaims unarmed;
    reject([&] { unarmed.commit(0, 1, 1); });
    // Armed diagnostic errors never escape into the inference caller. Null
    // backend rejects before any backend operation and permanently disarms.
    setenv("LUCE_DS41_SERIAL_BULK_HIST_DIR", "/tmp/serial-hist-invalid-owner", 1);
    dump_serial_bulk_histogram(nullptr, nullptr, 0, 0, 6, 991, 0, 1, {});
    dump_serial_bulk_histogram(nullptr, nullptr, 1, 0, 6, 991, 0, 1, {});
    unsetenv("LUCE_DS41_SERIAL_BULK_HIST_DIR");
}
