#pragma once
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include "common/serving_profile.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

namespace luce::common {
// A separate contract from the qualified <=5-row numerical operator. These
// descriptors alone do not authorize wider GPU execution or memory admission.
struct PagedMtpCohortSlot {
    int slot = -1;
    uint64_t generation = 0, request = 0, position = 0;
    uint32_t width = 0;
    ServingProfile serving_profile = ServingProfile::full;
};
struct PagedMtpCohortRows {
    static constexpr size_t max_slots = 4, max_width = 3, max_rows = 12;
    size_t slots = 0, rows = 0;
    std::array<PagedMtpCohortSlot, max_slots> sequences{};
    std::array<size_t, max_slots> offsets{};
    std::array<ds41_sample_row, max_rows> identities{};
    std::array<int, max_rows> row_slots{};
    std::array<uint32_t, max_rows> local_rows{};
    using Mask = std::array<uint8_t, max_rows>;

    static PagedMtpCohortRows make(const PagedMtpCohortSlot *input, size_t count,
                                 uint64_t max_context) {
        if (!input || !count || count > max_slots || !max_context)
            throw std::invalid_argument("MTP cohort geometry");
        PagedMtpCohortRows result;
        result.slots = count;
        for (size_t s = 0; s < count; ++s) {
            const auto &slot = input[s];
            (void)serving_profile_desired_expert_bits(slot.serving_profile);
            if (slot.slot < 0 || slot.slot >= int(max_slots) || !slot.generation || !slot.request ||
                !slot.width || slot.width > max_width || slot.position >= max_context ||
                slot.width > max_context - slot.position)
                throw std::invalid_argument("MTP cohort slot identity/range");
            for (size_t prior = 0; prior < s; ++prior)
                if (input[prior].slot == slot.slot)
                    throw std::invalid_argument("duplicate MTP cohort slot");
            result.sequences[s] = slot;
            result.offsets[s] = result.rows;
            for (uint32_t local = 0; local < slot.width; ++local) {
                const size_t row = result.rows++;
                result.identities[row] = {slot.request, slot.position + local, slot.generation, 1, uint64_t(slot.serving_profile)};
                result.row_slots[row] = slot.slot;
                result.local_rows[row] = local;
            }
        }
        return result;
    }
    Mask retained_mask(const uint32_t *prefixes, size_t count) const {
        if (!prefixes || count != slots)
            throw std::invalid_argument("MTP cohort prefix count");
        Mask mask{};
        for (size_t s = 0; s < slots; ++s) {
            if (prefixes[s] > sequences[s].width)
                throw std::invalid_argument("MTP cohort retained prefix");
            for (uint32_t local = 0; local < prefixes[s]; ++local)
                mask[offsets[s] + local] = 1;
        }
        return mask;
    }
    // Existing rollback/snapshot owners stay per slot. A prefix image is
    // written after every local row except the last. The row's global offset
    // must NEVER index the per-slot state arena. Local retained==width keeps
    // current state; 0 restores that slot's initial rollback; otherwise restore
    // its image[retained-1]. Journal images, by contrast, capture EVERY global
    // row and use layer-major [layer][global row][journal word] storage.
    std::optional<size_t> state_prefix_image(size_t global_row) const {
        if (global_row >= rows)
            throw std::out_of_range("MTP cohort snapshot row");
        const auto slot = row_slots[global_row];
        for (size_t s = 0; s < slots; ++s)
            if (sequences[s].slot == slot) {
                if (local_rows[global_row] + 1 == sequences[s].width) return std::nullopt;
                return local_rows[global_row];
            }
        throw std::logic_error("MTP cohort snapshot slot");
    }
};

// Input: one pre-cohort journal and ALL cumulative post-row journal images.
// Output: the exact observation journal obtained by replaying only the retained
// rows in original order. No target replay, rejected samples, or global-prefix
// approximation is needed. Output must be a distinct admitted mapping; callers
// publish it only after this function succeeds for every layer.
inline void merge_paged_mtp_cohort_journal(
        const PagedMtpCohortRows &cohort, const PagedMtpCohortRows::Mask &keep,
        const uint64_t *base, size_t base_bytes, const uint64_t *images, size_t images_bytes,
        size_t layers, size_t experts,
        uint64_t *output, size_t output_bytes) {
    if (!cohort.rows || cohort.rows > PagedMtpCohortRows::max_rows || !layers ||
        !experts || experts > 4096 || !base || !images || !output ||
        experts > (SIZE_MAX - sizeof(ds41_sample_tail)) / (2 * sizeof(uint64_t)))
        throw std::invalid_argument("MTP cohort journal geometry");
    const size_t words = 2 * experts + sizeof(ds41_sample_tail) / sizeof(uint64_t);
    if (layers > SIZE_MAX / words / sizeof(uint64_t) ||
        layers * words > SIZE_MAX / cohort.rows / sizeof(uint64_t))
        throw std::overflow_error("MTP cohort journal size");
    const size_t bytes = layers * words * sizeof(uint64_t);
    const size_t image_bytes = bytes * cohort.rows;
    if (base_bytes < bytes || images_bytes < image_bytes || !cohort.slots ||
        cohort.slots > PagedMtpCohortRows::max_slots)
        throw std::invalid_argument("MTP cohort journal input mapping");
    const auto canonical = PagedMtpCohortRows::make(cohort.sequences.data(), cohort.slots, UINT64_MAX);
    if (canonical.rows != cohort.rows)
        throw std::invalid_argument("MTP cohort journal manifest");
    for (size_t row = 0; row < cohort.rows; ++row)
        if (cohort.row_slots[row] != canonical.row_slots[row] ||
            cohort.local_rows[row] != canonical.local_rows[row] ||
            std::memcmp(&cohort.identities[row], &canonical.identities[row], sizeof(ds41_sample_row)))
            throw std::invalid_argument("MTP cohort journal row identity");
    for (size_t slot = 0; slot < cohort.slots; ++slot)
        if (cohort.offsets[slot] != canonical.offsets[slot])
            throw std::invalid_argument("MTP cohort journal row offset");
    const auto overlaps = [](const void *a, size_t an, const void *b, size_t bn) {
        const auto av = reinterpret_cast<uintptr_t>(a), bv = reinterpret_cast<uintptr_t>(b);
        if (an > UINTPTR_MAX - av || bn > UINTPTR_MAX - bv)
            throw std::overflow_error("MTP cohort journal address");
        return av < bv + bn && bv < av + an;
    };
    if (output_bytes < bytes || overlaps(output, bytes, base, bytes) ||
        overlaps(output, bytes, images, image_bytes))
        throw std::invalid_argument("MTP cohort journal output mapping");
    for (size_t row = 0; row < keep.size(); ++row)
        if (keep[row] > 1 || (row >= cohort.rows && keep[row]))
            throw std::invalid_argument("MTP cohort journal row mask");
    // Require a prefix per request even though observation algebra could merge
    // arbitrary subsets; target KV can only retain independent slot prefixes.
    for (size_t s = 0; s < cohort.slots; ++s) {
        bool rejected = false;
        for (size_t local = 0; local < cohort.sequences[s].width; ++local) {
            const bool retained = keep[cohort.offsets[s] + local];
            if (retained && rejected) throw std::invalid_argument("nonprefix MTP cohort retention");
            rejected |= !retained;
        }
    }
    std::memcpy(output, base, bytes);
    for (size_t layer = 0; layer < layers; ++layer) {
        const auto *initial = base + layer * words;
        auto *merged = output + layer * words;
        auto &tail = *reinterpret_cast<ds41_sample_tail *>(merged + 2 * experts);
        if (tail.magic != DS41_SAMPLE_MAGIC || !tail.cadence || tail.enabled != 1)
            throw std::invalid_argument("MTP cohort journal capture contract");
        for (size_t row = 0; row < cohort.rows; ++row) {
            const auto *before = row ? images + (layer * cohort.rows + row - 1) * words : initial;
            const auto *after = images + (layer * cohort.rows + row) * words;
            // A compact row contributes no full-model promotion/calibration
            // evidence, but must still provide its complete cumulative image.
            if (cohort.identities[row].serving_profile != uint64_t(ServingProfile::full)) {
                if (std::memcmp(before,after,words*sizeof(uint64_t)))
                    throw std::invalid_argument("fast MTP row changed full-model journal");
                continue;
            }
            const auto &old_tail = *reinterpret_cast<const ds41_sample_tail *>(before + 2 * experts);
            const auto &new_tail = *reinterpret_cast<const ds41_sample_tail *>(after + 2 * experts);
            if (new_tail.magic != tail.magic || new_tail.enabled != tail.enabled ||
                new_tail.cadence != tail.cadence || new_tail.epoch != tail.epoch ||
                new_tail.request_hash != tail.request_hash || new_tail.base_position != tail.base_position ||
                new_tail.dropped != tail.dropped || old_tail.counter == UINT64_MAX ||
                new_tail.counter != old_tail.counter + 1)
                throw std::invalid_argument("MTP cohort journal row image");
            uint64_t routes = 0;
            for (size_t expert = 0; expert < experts; ++expert) {
                const uint64_t all = after[expert] - before[expert];
                const uint64_t native = after[experts + expert] - before[experts + expert];
                if (all > DS41_SAMPLE_ROUTES || native > all || routes > DS41_SAMPLE_ROUTES - all)
                    throw std::invalid_argument("MTP cohort journal route delta");
                routes += all;
                if (keep[row]) { merged[expert] += all; merged[experts + expert] += native; }
            }
            const auto &identity = cohort.identities[row];
            const ds41_sample_record *sample = nullptr;
            for (const auto &record : new_tail.records)
                if (record.sequence == new_tail.counter) {
                    if (sample || record.request_hash != identity.request_hash ||
                        record.position != identity.position || record.precision_epoch != new_tail.epoch)
                        throw std::invalid_argument("MTP cohort journal sample identity");
                    sample = &record;
                }
            if (bool(sample) != bool(ds41_sample_row_due(identity, tail.cadence)))
                throw std::invalid_argument("MTP cohort journal missing/spurious sample");
            if (!keep[row]) continue;
            if (tail.counter == UINT64_MAX) throw std::overflow_error("MTP cohort journal counter");
            ++tail.counter;
            if (sample) {
                auto &destination = tail.records[tail.records[0].sequence <= tail.records[1].sequence ? 0 : 1];
                destination = *sample;
                destination.sequence = tail.counter;
            }
        }
    }
}
} // namespace luce::common
