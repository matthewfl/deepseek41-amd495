#include "deepseek4/paged_mtp_cohort_journal.h"
#include <cassert>
#include <cstdio>
#include <vector>
#include <type_traits>
using namespace luce::common;
constexpr size_t experts = 8, layers = 3;
constexpr size_t words = 2 * experts + sizeof(ds41_sample_tail) / 8;
using Journal = std::vector<uint64_t>;
static ds41_sample_tail &tail(uint64_t *journal) {
    return *reinterpret_cast<ds41_sample_tail *>(journal + 2 * experts);
}
// Independent direct observation replay. The merger never receives route IDs,
// weights, activations or this oracle: only cumulative post-row journal images.
static void capture(uint64_t *journal, const ds41_sample_row &row, size_t row_number) {
    if (row.serving_profile != 0) return;
    const size_t expert = (row.position + row.request_hash) % experts;
    ++journal[expert];
    if (row_number % 2) ++journal[experts + expert];
    auto &sample_tail = tail(journal);
    ++sample_tail.counter;
    if (!ds41_sample_row_due(row, sample_tail.cadence)) return;
    auto &record = sample_tail.records[
        sample_tail.records[0].sequence <= sample_tail.records[1].sequence ? 0 : 1];
    record = {};
    record.sequence = sample_tail.counter;
    record.request_hash = row.request_hash;
    record.position = row.position;
    record.precision_epoch = sample_tail.epoch;
    record.ids[0] = int32_t(expert);
    record.routing[0] = float(row_number + 1);
    record.formats[0] = row_number % 2 ? 4 : 2;
    for (size_t i = 0; i < DS41_SAMPLE_WIDTH; ++i)
        record.values[i] = float(row_number * DS41_SAMPLE_WIDTH + i);
}
template<class Call> static void fails(Call call) {
    bool failed = false;
    try { call(); } catch (const std::exception &) { failed = true; }
    assert(failed);
}
int main() {
    static_assert(std::is_trivial_v<ds41_sample_row>);
    static_assert(std::is_standard_layout_v<ds41_sample_row>);
    static_assert(uint64_t(ServingProfile::full)==0 && uint64_t(ServingProfile::fast_1bit)==1 &&
                  uint64_t(ServingProfile::fast_2bit)==2);
    const std::array<PagedMtpCohortSlot, 4> slots{{
        {3, 11, 1, 131073, 3}, {0, 7, 2, 131074, 3},
        {2, 19, 3, 131075, 3}, {1, 4, 4, 131076, 3}}};
    const auto cohort = PagedMtpCohortRows::make(slots.data(), slots.size(), 401408);
    assert(cohort.rows == 12 && cohort.slots == 4);
    { // Gathered MTP rows retain each sequence's policy, including padded widths.
        auto mixed = slots;
        mixed[1].serving_profile = ServingProfile::fast_1bit;
        mixed[2].serving_profile = ServingProfile::fast_2bit;
        auto rows = PagedMtpCohortRows::make(mixed.data(), mixed.size(), 401408);
        for (size_t r=0; r<rows.rows; ++r)
            assert(rows.identities[r].serving_profile == uint64_t(mixed[r/3].serving_profile));
        mixed[0].serving_profile = static_cast<ServingProfile>(99);
        fails([&] { PagedMtpCohortRows::make(mixed.data(), mixed.size(), 401408); });
    }

    for (size_t row = 0; row < cohort.rows; ++row) {
        assert(cohort.row_slots[row] == slots[row / 3].slot);
        if (row % 3 == 2) assert(!cohort.state_prefix_image(row));
        else assert(cohort.state_prefix_image(row) == row % 3);
    }
    fails([&] { cohort.state_prefix_image(12); });
    fails([&] { PagedMtpCohortRows::make(slots.data(), 5, 401408); });
    auto malformed = slots;
    malformed[1].slot = malformed[0].slot;
    fails([&] { PagedMtpCohortRows::make(malformed.data(), 4, 401408); });
    malformed = slots; malformed[0].generation = 0;
    fails([&] { PagedMtpCohortRows::make(malformed.data(), 4, 401408); });
    malformed = slots; malformed[0].position = 401407;
    fails([&] { PagedMtpCohortRows::make(malformed.data(), 4, 401408); });
    malformed = slots; malformed[0].width = 4;
    fails([&] { PagedMtpCohortRows::make(malformed.data(), 4, 401408); });

    malformed = slots; malformed[0].position = UINT64_MAX - 1;
    fails([&] { PagedMtpCohortRows::make(malformed.data(), 4, UINT64_MAX); });
    auto mixed = slots;
    mixed[0].width = 1; mixed[1].width = 2; mixed[3].width = 1;
    const auto mixed_rows = PagedMtpCohortRows::make(mixed.data(), 4, 401408);
    assert(mixed_rows.rows == 7 && mixed_rows.offsets[0] == 0 && mixed_rows.offsets[1] == 1 &&
        mixed_rows.offsets[2] == 3 && mixed_rows.offsets[3] == 6);
    assert(!mixed_rows.state_prefix_image(0) && mixed_rows.state_prefix_image(1) == 0 &&
        !mixed_rows.state_prefix_image(2) && !mixed_rows.state_prefix_image(6));
    const uint32_t bad_prefixes[]{4,3,3,3};
    fails([&] { cohort.retained_mask(bad_prefixes, 4); });
    fails([&] { cohort.retained_mask(bad_prefixes, 3); });
    size_t cases = 0;
    for (int profile_mix : {0,1,2}) {
    auto serving_slots=slots;
    if (profile_mix) {
        serving_slots[1].serving_profile=ServingProfile::fast_1bit;
        serving_slots[2].serving_profile=ServingProfile::fast_2bit;
    }
    if (profile_mix==2) {
        serving_slots[0].serving_profile=ServingProfile::fast_2bit;
        serving_slots[3].serving_profile=ServingProfile::fast_1bit;
    }
    const auto cohort=PagedMtpCohortRows::make(serving_slots.data(),serving_slots.size(),401408);
    for (uint64_t cadence : {1, 2, 5, 32}) {
        Journal base(layers * words), images(layers * cohort.rows * words), output(base.size());
        for (size_t layer = 0; layer < layers; ++layer) {
            auto *journal = base.data() + layer * words;
            for (size_t expert = 0; expert < experts; ++expert) journal[expert] = 17 + expert;
            auto &initial = tail(journal);
            initial.magic = DS41_SAMPLE_MAGIC; initial.enabled = 1;
            initial.counter = 100; initial.epoch = layer + 5; initial.cadence = cadence;
            initial.records[0].sequence = 98; initial.records[1].sequence = 99;
            Journal running(journal, journal + words);
            for (size_t row = 0; row < cohort.rows; ++row) {
                capture(running.data(), cohort.identities[row], row);
                std::memcpy(images.data() + (layer * cohort.rows + row) * words,
                            running.data(), words * 8);
            }
        }
        auto merge = [&](const auto &mask, const auto &input_images) {
            merge_paged_mtp_cohort_journal(cohort, mask, base.data(), base.size() * 8,
                input_images.data(), input_images.size() * 8, layers, experts,
                output.data(), output.size() * 8);
        };
        // All 4^4 independent prefix cuts, including cancellation and complete
        // acceptance. Mixed cuts cannot be represented by one global prefix.
        for (uint32_t a = 0; a <= 3; ++a) for (uint32_t b = 0; b <= 3; ++b)
        for (uint32_t c = 0; c <= 3; ++c) for (uint32_t d = 0; d <= 3; ++d) {
            const uint32_t prefixes[]{a,b,c,d};
            const auto mask = cohort.retained_mask(prefixes, 4);
            merge(mask, images);
            auto expected = base;
            for (size_t layer = 0; layer < layers; ++layer)
                for (size_t row = 0; row < cohort.rows; ++row)
                    if (mask[row]) capture(expected.data() + layer * words, cohort.identities[row], row);
            assert(output == expected);
            ++cases;
        }
        if (profile_mix) {
            auto corrupt=images;
            const size_t fast_row=cohort.offsets[1];
            corrupt[fast_row*words]++;
            const uint32_t canceled[]{0,0,0,0};
            fails([&] { merge(cohort.retained_mask(canceled,4),corrupt); });
        }
        const uint32_t full[]{3,3,3,3};
        auto mask = cohort.retained_mask(full, 4);
        auto bad_images = images;
        bad_images[0] += 7;
        fails([&] { merge(mask, bad_images); });
        bad_images = images;
        tail(bad_images.data()).counter += 1;
        fails([&] { merge(mask, bad_images); });
        mask[0] = 0;
        fails([&] { merge(mask, images); });
        mask = cohort.retained_mask(full, 4);
        bad_images = images;
        auto &bad_sample = tail(bad_images.data());
        if (ds41_sample_row_due(cohort.identities[0], cadence)) {
            for (auto &record : bad_sample.records)
                if (record.sequence == bad_sample.counter) record.request_hash ^= 17;
            fails([&] { merge(mask, bad_images); });
        }
        auto bad_manifest = cohort;
        bad_manifest.identities[0].slot_generation += 1;
        fails([&] { merge_paged_mtp_cohort_journal(bad_manifest, mask, base.data(), base.size() * 8,
            images.data(), images.size() * 8, layers, experts, output.data(), output.size() * 8); });
        fails([&] { merge_paged_mtp_cohort_journal(cohort, mask, base.data(), base.size() * 8,
            images.data(), images.size() * 8 - 1, layers, experts, output.data(), output.size() * 8); });
        fails([&] { merge_paged_mtp_cohort_journal(cohort, mask, base.data(), base.size() * 8,
            images.data(), images.size() * 8, layers, experts, base.data(), base.size() * 8); });
    }
    }
    std::printf("PASS %zu mixed-profile/prefix/cadence journal merges equal independent accepted-row replay; manifest and mapping rejection\n", cases);
}
