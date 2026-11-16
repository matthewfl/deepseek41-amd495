#pragma once
// CPU-only exact degree replay. Reproduces occupancy, not token co-occurrence.
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <vector>
namespace ds41_ffn_replay {
struct Histogram {
    int tokens = 0;
    std::vector<int32_t> counts;
    std::vector<uint8_t> formats;
};
inline void validate(const Histogram &h) {
    if (h.tokens < 6 || h.tokens > 8192 || h.counts.size() < 6 || h.counts.size() > 4096 ||
        h.formats.size() != h.counts.size())
        throw std::runtime_error("exact replay dimensions invalid");
    uint64_t total = 0;
    for (size_t e = 0; e < h.counts.size(); ++e) {
        if (h.counts[e] < 0 || h.counts[e] > h.tokens ||
            (h.formats[e] != 1 && h.formats[e] != 4 && h.formats[e] != 16))
            throw std::runtime_error("exact replay marginal/format invalid");
        total += uint64_t(h.counts[e]);
    }
    if (total != uint64_t(h.tokens) * 6)
        throw std::runtime_error("exact replay route total invalid");
}
inline void validate_routes(const Histogram &h, const std::vector<int32_t> &ids) {
    validate(h);
    if (ids.size() != size_t(h.tokens) * 6)
        throw std::runtime_error("exact replay route extent invalid");
    std::vector<int32_t> counts(h.counts.size(), 0);
    for (int t = 0; t < h.tokens; ++t)
        for (int r = 0; r < 6; ++r) {
            const auto e = ids[size_t(t) * 6 + r];
            if (e < 0 || size_t(e) >= counts.size())
                throw std::runtime_error("exact replay route ID invalid");
            for (int j = 0; j < r; ++j)
                if (e == ids[size_t(t) * 6 + j])
                    throw std::runtime_error("exact replay duplicate expert within token");
            ++counts[e];
        }
    if (counts != h.counts)
        throw std::runtime_error("exact replay reconstructed counts differ");
}
inline std::vector<int32_t> routes(const Histogram &h) {
    validate(h);
    // Uniform token degree six: sum=6*T and max count<=T suffice. Havel-Hakimi
    // connects each next token to the six largest residual expert degrees.
    // Defer reinsertion until all six were selected, prohibiting duplicates.
    struct Entry {
        int remaining, expert;
    };
    struct Less {
        bool operator()(const Entry &a, const Entry &b) const {
            return a.remaining != b.remaining ? a.remaining < b.remaining : a.expert > b.expert;
        }
    };
    std::priority_queue<Entry, std::vector<Entry>, Less> heap;
    for (size_t e = 0; e < h.counts.size(); ++e)
        if (h.counts[e])
            heap.push({h.counts[e], int(e)});
    std::vector<int32_t> ids(size_t(h.tokens) * 6);
    for (int t = 0; t < h.tokens; ++t) {
        std::array<Entry, 6> chosen;
        for (int r = 0; r < 6; ++r) {
            if (heap.empty())
                throw std::runtime_error("exact replay degree allocation failed");
            chosen[r] = heap.top();
            heap.pop();
            ids[size_t(t) * 6 + r] = chosen[r].expert;
        }
        for (auto entry : chosen)
            if (--entry.remaining)
                heap.push(entry);
    }
    if (!heap.empty())
        throw std::runtime_error("exact replay residual degrees remain");
    validate_routes(h, ids);
    return ids;
}
inline int64_t integer(const nlohmann::json &j, int64_t maximum) {
    if (!j.is_number_integer())
        throw std::runtime_error("exact replay metadata requires integer");
    if (j.is_number_unsigned()) {
        const auto n = j.get<uint64_t>();
        if (n > uint64_t(maximum))
            throw std::runtime_error("exact replay integer out of range");
        return int64_t(n);
    }
    const auto n = j.get<int64_t>();
    if (n < 0 || n > maximum)
        throw std::runtime_error("exact replay integer out of range");
    return n;
}
inline Histogram parse(const nlohmann::json &j) {
    if (!j.is_object() || integer(j.at("schema"), 1) != 1 || j.at("diagnostic_only") != true ||
        j.at("serial") != true || integer(j.at("routes"), 6) != 6)
        throw std::runtime_error("not a serial bulk histogram");
    Histogram h;
    h.tokens = int(integer(j.at("tokens"), 8192));
    const auto experts = integer(j.at("experts"), 4096);
    const auto &counts = j.at("expert_counts");
    const auto &formats = j.at("formats");
    if (!counts.is_array() || !formats.is_array() || counts.size() != size_t(experts) ||
        formats.size() != size_t(experts))
        throw std::runtime_error("exact replay arrays invalid");
    uint64_t native = 0, iq1 = 0, iq2 = 0;
    for (size_t e = 0; e < counts.size(); ++e) {
        h.counts.push_back(int32_t(integer(counts[e], h.tokens)));
        h.formats.push_back(uint8_t(integer(formats[e], 16)));
        (h.formats.back() == 4 ? native : h.formats.back() == 1 ? iq1 : iq2) += h.counts.back();
    }
    validate(h);
    if (integer(j.at("total_routes"), 49152) != int64_t(h.tokens) * 6 ||
        integer(j.at("native_routes"), 49152) != int64_t(native) ||
        integer(j.at("iq1_routes"), 49152) != int64_t(iq1) ||
        integer(j.at("iq2_routes"), 49152) != int64_t(iq2))
        throw std::runtime_error("exact replay captured totals differ");
    return h;
}
inline Histogram load(const char *path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("exact replay histogram open failed");
    std::string bytes(65537, '\0');
    file.read(bytes.data(), bytes.size());
    const auto n = file.gcount();
    if (file.bad())
        throw std::runtime_error("exact replay histogram read failed");
    if (n > 65536)
        throw std::runtime_error("exact replay histogram exceeds capture bound");
    bytes.resize(size_t(n));
    return parse(nlohmann::json::parse(bytes));
}
} // namespace ds41_ffn_replay
