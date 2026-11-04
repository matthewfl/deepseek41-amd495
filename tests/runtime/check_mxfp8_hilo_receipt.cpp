#include "deepseek4/mxfp8_hilo_projection.h"
#include <cassert>
#include <type_traits>
#include <vector>

int main() {
    using luce::deepseek4::Mxfp8HiloAdmissionReceipt;
    static_assert(!std::is_default_constructible_v<Mxfp8HiloAdmissionReceipt>);
    static_assert(!std::is_copy_assignable_v<Mxfp8HiloAdmissionReceipt>);
    auto *ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    auto *weight = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP8, 2304, 5120);
    // Fake opaque device/buffer identities: this is a CPU-only metadata test.
    int device_span = 1, buffer_owner = 2;
    weight->data = &device_span;
    weight->buffer = reinterpret_cast<ggml_backend_buffer_t>(&buffer_owner);
    std::vector<unsigned char> payload(ggml_nbytes(weight), 0);
    for (std::size_t offset = 0; offset < payload.size(); offset += 264) {
        for (int i = 0; i < 8; ++i) payload[offset + i] = 120;
        payload[offset + 8] = 62;
    }
    auto owner = std::make_shared<const int>(7);
    constexpr int role = GGML_DS41_MXFP8_HILO_SHARED_DOWN;
    auto receipt = Mxfp8HiloAdmissionReceipt::admit(payload.data(), payload.size(), weight, owner, role);
    assert(receipt && receipt->matches(weight, owner, role));
    auto copied_owner = owner;
    assert(receipt->matches(weight, copied_owner, role));
    auto alias_owner = std::shared_ptr<const void>(owner, owner.get());
    assert(receipt->matches(weight, alias_owner, role));
    assert(!receipt->matches(weight, std::make_shared<const int>(7), role));
    // Equal raw pointer with a different control block is not the same owner.
    std::shared_ptr<const void> foreign_control(owner.get(), [](const void *) {});
    assert(!receipt->matches(weight, foreign_control, role));
    assert(!receipt->matches(nullptr, owner, role));
    assert(!receipt->matches(weight, {}, role));
    assert(!receipt->matches(weight, owner, GGML_DS41_MXFP8_HILO_OUTPUT_B));
    ggml_tensor clone = *weight;
    assert(!receipt->matches(&clone, owner, role));
    const ggml_tensor original = *weight;
    auto reject_mutation = [&](auto mutate) { mutate(*weight); assert(!receipt->matches(weight, owner, role)); *weight = original; };
    reject_mutation([](auto &w) { w.data = nullptr; });
    reject_mutation([](auto &w) { w.buffer = nullptr; });
    reject_mutation([](auto &w) { w.type = GGML_TYPE_Q8_0; });
    for (int axis = 0; axis < 4; ++axis) {
        reject_mutation([&](auto &w) { ++w.ne[axis]; });
        reject_mutation([&](auto &w) { ++w.nb[axis]; });
    }
    reject_mutation([&](auto &w) { w.view_src = &clone; });
    reject_mutation([](auto &w) { w.view_offs = 16; });
    assert(!Mxfp8HiloAdmissionReceipt::admit(payload.data(), payload.size() - 1, weight, owner, role));
    assert(!Mxfp8HiloAdmissionReceipt::admit(payload.data(), payload.size(), weight, {}, role));
    assert(!Mxfp8HiloAdmissionReceipt::admit(payload.data(), payload.size(), weight, owner, 99));
    std::shared_ptr<const void> ownerless_alias(std::shared_ptr<const void>{}, &device_span);
    assert(!Mxfp8HiloAdmissionReceipt::admit(payload.data(), payload.size(), weight, ownerless_alias, role));
    payload[8] = 127;
    assert(!Mxfp8HiloAdmissionReceipt::admit(payload.data(), payload.size(), weight, owner, role));
    // Trusted graph helper tags only the matched q8–12 role in an explicitly
    // admitted typed cohort; metadata descriptors alone supply no receipt.
    std::vector<Mxfp8HiloAdmissionReceipt> roster{*receipt};
    auto *input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, 12);
    using luce::deepseek4::build_admitted_mxfp8_hilo_projection;
    auto project = [&](bool typed, bool enabled, int requested_role = GGML_DS41_MXFP8_HILO_SHARED_DOWN) {
        return build_admitted_mxfp8_hilo_projection(ctx, weight, input, requested_role,
            owner, roster, typed, enabled);
    };
    assert(!project(true, false)); assert(!project(false, true));
    assert(!project(true, true, GGML_DS41_MXFP8_HILO_Q_B));
    auto *wide = project(true, true); assert(wide && wide->src[0] == weight && wide->src[1] == input);
    assert(wide->op_params[12] == GGML_DS41_MXFP8_HILO_TAG && wide->op_params[13] == role && wide->ne[1] == 12);
    for(int rows=1;rows<=13;++rows) {
        input->ne[1]=rows;
        assert(bool(project(true,true))==(rows>=9&&rows<=12));
    }
    input->ne[1]=12;
    assert(!build_admitted_mxfp8_hilo_projection(ctx, weight, input, role, owner, {}, true, true));
    roster.clear();
    // The immutable receipt retains the owner independently of the caller.
    std::weak_ptr<const int> retained = owner;
    owner.reset(); copied_owner.reset(); alias_owner.reset();
    assert(!retained.expired());
    receipt.reset(); assert(retained.expired());
    ggml_free(ctx);
}
