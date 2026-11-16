#include "ffn_exact_route_replay.h"
#include <cassert>
#include <numeric>
#include <random>
using namespace ds41_ffn_replay;
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    assert(caught);
}
static nlohmann::json metadata(const Histogram &h) {
    uint64_t native = 0, iq1 = 0, iq2 = 0;
    for (size_t e = 0; e < h.counts.size(); ++e)
        (h.formats[e] == 4 ? native : h.formats[e] == 1 ? iq1 : iq2) += h.counts[e];
    return {{"schema", 1},
            {"diagnostic_only", true},
            {"serial", true},
            {"tokens", h.tokens},
            {"routes", 6},
            {"experts", h.counts.size()},
            {"expert_counts", h.counts},
            {"formats", h.formats},
            {"total_routes", uint64_t(h.tokens) * 6},
            {"native_routes", native},
            {"iq1_routes", iq1},
            {"iq2_routes", iq2}};
}
static void roundtrip(const Histogram &h) {
    auto parsed = parse(nlohmann::json::parse(metadata(h).dump()));
    assert(parsed.tokens == h.tokens && parsed.counts == h.counts && parsed.formats == h.formats);
    auto generated = routes(parsed);
    validate_routes(h, generated);
    assert(generated == routes(h));
}
int main() {
    std::mt19937 rng(20261115);
    // Derive feasible marginals from distinct real route rows, then discard
    // those rows and reconstruct independently. Covers zero/hot/tied experts.
    for (int trial = 0; trial < 250; ++trial) {
        const int experts = 6 + rng() % 100, tokens = 6 + rng() % 250;
        Histogram h{tokens, std::vector<int32_t>(experts, 0), std::vector<uint8_t>(experts)};
        std::vector<int> choices(experts);
        std::iota(choices.begin(), choices.end(), 0);
        for (int e = 0; e < experts; ++e)
            h.formats[e] = std::array<uint8_t, 3>{1, 4, 16}[rng() % 3];
        for (int t = 0; t < tokens; ++t) {
            std::shuffle(choices.begin(), choices.end(), rng);
            for (int k = 0; k < 6; ++k)
                ++h.counts[choices[k]];
        }
        roundtrip(h);
    }
    Histogram large{8192, std::vector<int32_t>(384, 128), std::vector<uint8_t>(384, 4)};
    roundtrip(large);
    Histogram extremes{8192, std::vector<int32_t>(384, 0), std::vector<uint8_t>(384, 1)};
    for (int e = 0; e < 6; ++e)
        extremes.counts[e] = 8192;
    roundtrip(extremes);
    // Concentrated nonuniform actual dimensions, all three codec groups.
    Histogram skew{4096, std::vector<int32_t>(384, 0), std::vector<uint8_t>(384, 16)};
    for (int e = 0; e < 4; ++e) {
        skew.counts[e] = 4096;
        skew.formats[e] = 4;
    }
    for (int e = 4; e < 20; ++e) {
        skew.counts[e] = 512;
        skew.formats[e] = e % 2 ? 1 : 16;
    }
    roundtrip(skew);
    rejects([&] {
        auto x = large;
        x.counts[0] = -1;
        routes(x);
    });
    rejects([&] {
        auto x = large;
        x.counts[0] = 8193;
        routes(x);
    });
    rejects([&] {
        auto x = large;
        x.counts[0]++;
        routes(x);
    });
    rejects([&] {
        auto x = large;
        x.formats[0] = 2;
        routes(x);
    });
    rejects([&] {
        auto x = large;
        x.formats.pop_back();
        routes(x);
    });
    rejects([&] {
        auto x = large;
        x.tokens = 8193;
        routes(x);
    });
    rejects([&] {
        Histogram x{6, std::vector<int32_t>(5, 6), std::vector<uint8_t>(5, 4)};
        routes(x);
    });
    rejects([&] {
        auto ids = routes(skew);
        ids[1] = ids[0];
        validate_routes(skew, ids);
    });
    rejects([&] {
        auto ids = routes(skew);
        ids[0] = 384;
        validate_routes(skew, ids);
    });
    rejects([&] {
        auto ids = routes(skew);
        ids.pop_back();
        validate_routes(skew, ids);
    });
    auto j = metadata(skew);
    rejects([&] {
        auto x = j;
        x["expert_counts"][0] = 4096.0;
        parse(x);
    });
    rejects([&] {
        auto x = j;
        x["expert_counts"][0] = UINT64_MAX;
        parse(x);
    });
    rejects([&] {
        auto x = j;
        x["serial"] = false;
        parse(x);
    });
    rejects([&] {
        auto x = j;
        x["iq1_routes"] = 0;
        parse(x);
    });
    rejects([&] {
        auto x = j;
        x.erase("formats");
        parse(x);
    });
}
