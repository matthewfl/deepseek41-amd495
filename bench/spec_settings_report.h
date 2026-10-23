#pragma once
#include <nlohmann/json.hpp>

// Pure reporting: missing asynchronous owner telemetry is unknown, never zero.
inline int finalize_spec_settings_report(nlohmann::json &report, bool tokens_equal) {
    using json = nlohmann::json;
    const auto &metrics = report.at("final_backend");
    const auto owner = metrics.find("owner");
    const auto valid_counter = [](const json &object, const char *name) {
        const auto value = object.find(name);
        return value != object.end() &&
            (value->is_number_unsigned() || (value->is_number_integer() && value->get<int64_t>() >= 0));
    };
    const bool available = owner != metrics.end() && owner->is_object() &&
        valid_counter(*owner, "published") && valid_counter(*owner, "compact_published");
    report["execution_completed"] = true;
    report["all_tokens_equal"] = tokens_equal;
    report["valid_token_timing_comparison"] = tokens_equal;
    report["owner_metrics_available"] = available;
    report["headline_eligible"] = false; // Offline, frozen comparison only.
    if (available) {
        const bool unchanged = (*owner)["published"] == 0 && (*owner)["compact_published"] == 0;
        report["publications_unchanged"] = unchanged;
        report["publication_verification"] = unchanged ? "verified_zero" : "nonzero_publications";
        report["valid_comparison"] = tokens_equal && unchanged;
        return tokens_equal && unchanged ? 0 : 1;
    }
    report["publications_unchanged"] = nullptr;
    report["publication_verification"] = "unavailable_owner_snapshot";
    report["publication_verification_detail"] =
        "The standalone executor did not obtain an owner-counter snapshot. "
        "Token/timing results are complete; zero publications are unverified.";
    report["valid_comparison"] = false;
    return tokens_equal ? 2 : 1;
}
