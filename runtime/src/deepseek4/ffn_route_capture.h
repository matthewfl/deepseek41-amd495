#pragma once
// Explicitly armed, untimed diagnostics only. Never supplies routing policy.
#include <cmath>
#include <cstdint>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
#include <nlohmann/json.hpp>

namespace luce::deepseek4::ffn_route_diagnostic {
using Json = nlohmann::json;
// Parsing and accounting are independent of HIP/GGML for CPU qualification.
inline Json summarize(const Json &rows, int experts, uint64_t q2_expert_bytes) {
    if (!rows.is_array() || rows.empty() || rows.size() > 5 || experts < 1)
        throw std::invalid_argument("invalid route capture geometry");
    std::map<int, unsigned> occurrences, compact_occurrences;
    uint64_t active = 0, compact = 0, invalid = 0, zero = 0, duplicates = 0;
    for (const auto &row : rows) {
        if (!row.is_array() || row.empty() || row.size() > 32)
            throw std::invalid_argument("invalid route capture row");
        std::set<int> seen, compact_seen;
        for (const auto &route : row) {
            if (!route.at("id").is_number_integer() || !route.at("weight").is_number())
                throw std::invalid_argument("invalid route capture scalar");
            const int64_t parsed_id = route.at("id").get<int64_t>();
            const double weight = route.at("weight").get<double>();
            if (!std::isfinite(weight)) throw std::invalid_argument("nonfinite route capture weight");
            if (parsed_id < 0 || parsed_id >= experts) { ++invalid; continue; }
            const int id = int(parsed_id);
            if (weight == 0) { ++zero; continue; }
            ++active;
            if (seen.insert(id).second) ++occurrences[id];
            else ++duplicates;
            if (route.contains("format") && route.at("format").get<int>() == 16) {
                ++compact;
                if (compact_seen.insert(id).second) ++compact_occurrences[id];
            }
        }
    }
    std::vector<uint64_t> histogram(rows.size() + 1), compact_histogram(rows.size() + 1);
    for (const auto &[id, n] : occurrences) { (void)id; ++histogram.at(n); }
    for (const auto &[id, n] : compact_occurrences) { (void)id; ++compact_histogram.at(n); }
    const uint64_t unique = occurrences.size(), compact_unique = compact_occurrences.size();
    return {{"active_slots", active}, {"invalid_id_slots", invalid}, {"zero_weight_slots", zero},
            {"duplicate_slots_within_token", duplicates}, {"unique_experts", unique},
            {"experts_by_token_multiplicity", histogram},
            {"potential_weight_reads_saved", active - unique},
            {"compact_active_slots", compact}, {"compact_unique_experts", compact_unique},
            {"compact_experts_by_token_multiplicity", compact_histogram},
            {"q2_expert_payload_bytes", q2_expert_bytes},
            {"q2_payload_bytes_without_reuse", compact * q2_expert_bytes},
            {"q2_payload_bytes_with_perfect_reuse", compact_unique * q2_expert_bytes},
            {"q2_potential_payload_bytes_saved", (compact - compact_unique) * q2_expert_bytes},
            {"scope", "nonzero-route payload upper bound; excludes cache effects, activation work and dispatch overhead"}};
}

class Capture {
    std::filesystem::path directory_;
    Json metadata_;
    bool active_ = false;
    void write_json(const char *name, const Json &value) const {
        const auto destination = directory_ / name;
        const auto temporary = destination.string() + ".tmp";
        std::ofstream out(temporary);
        out << value.dump(2) << '\n'; out.close();
        if (!out) throw std::runtime_error("FFN route capture write failed");
        std::filesystem::rename(temporary, destination);
    }
  public:
    Capture(bool eligible, const int64_t *positions, const int32_t *slots, unsigned q) {
        if (!eligible || !positions || !slots || q < 2 || q > 5) return;
        for (unsigned t = 0; t < q; ++t)
            if (slots[t] < 0 || slots[t] != slots[0] || positions[t] != positions[0] + t) return;
        const char *path = std::getenv("LUCE_DS41_FFN_ROUTE_CAPTURE_DIR");
        if (!path || !*path) return;
        directory_ = path;
        std::error_code error;
        if (std::filesystem::exists(directory_ / "claimed", error)) return;
        std::filesystem::rename(directory_ / "arm", directory_ / "claimed", error);
        if (error) return;
        active_ = true;
        metadata_ = {{"schema", "ds41-typed-ffn-routes-v1"}, {"q", q},
                     {"positions", std::vector<int64_t>(positions, positions + q)},
                     {"slots", std::vector<int32_t>(slots, slots + q)},
                     {"untimed_diagnostic", true}, {"scope", "consecutive paged verification"}};
        try {
            std::ifstream arm(directory_ / "claimed");
            if (arm.peek() != std::char_traits<char>::eof()) arm >> metadata_["provenance"];
        } catch (const std::exception &e) { fail(e.what()); }
    }
    ~Capture() { if (active_) fail("forward did not complete route capture"); }
    bool active() const { return active_; }
    void fail(const std::string &error) noexcept {
        if (!active_) return;
        try { metadata_["success"] = false; metadata_["error"] = error; write_json("metadata.json", metadata_); }
        catch (...) {}
        std::fprintf(stderr, "[ds41-ffn-route-capture] failed: %s\n", error.c_str());
        active_ = false;
    }
    void finish(Json layers) {
        if (!active_) return;
        try {
            Json histogram = {{"layers", Json::array()}, {"q2_payload_bytes_without_reuse", 0u},
                              {"q2_payload_bytes_with_perfect_reuse", 0u}, {"q2_potential_payload_bytes_saved", 0u},
                              {"experts_by_token_multiplicity", std::vector<uint64_t>(metadata_.at("q").get<size_t>() + 1)},
                              {"compact_experts_by_token_multiplicity", std::vector<uint64_t>(metadata_.at("q").get<size_t>() + 1)}};
            for (const auto &layer : layers) {
                histogram["layers"].push_back({{"layer", layer.at("layer")}, {"summary", layer.at("summary")}});
                for (const auto *key : {"experts_by_token_multiplicity", "compact_experts_by_token_multiplicity"})
                    for (size_t k = 0; k < histogram[key].size(); ++k)
                        histogram[key][k] = histogram[key][k].get<uint64_t>() + layer.at("summary").at(key).at(k).get<uint64_t>();
                for (const auto *key : {"q2_payload_bytes_without_reuse", "q2_payload_bytes_with_perfect_reuse",
                                       "q2_potential_payload_bytes_saved"})
                    histogram[key] = histogram[key].get<uint64_t>() + layer.at("summary").at(key).get<uint64_t>();
            }
            const auto before = histogram["q2_payload_bytes_without_reuse"].get<uint64_t>();
            const auto after = histogram["q2_payload_bytes_with_perfect_reuse"].get<uint64_t>();
            histogram["q2_payload_fraction_saved"] = before ? double(before - after) / before : 0.;
            histogram["q2_weight_only_speedup_bound"] = after ? double(before) / after : 1.;
            histogram["scope"] = "one untimed forward; payload bound is not a kernel speedup prediction";
            write_json("routes.json", layers); write_json("histogram.json", histogram);
            metadata_["success"] = true; metadata_["layers"] = layers.size();
            write_json("metadata.json", metadata_);
            std::fprintf(stderr, "[ds41-ffn-route-capture] complete %s layers=%zu\n", directory_.c_str(), layers.size());
            active_ = false;
        } catch (const std::exception &e) { fail(e.what()); }
    }
};
}
