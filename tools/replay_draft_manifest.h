#pragma once
#include <nlohmann/json.hpp>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds41_replay {
namespace fs = std::filesystem;
using Json = nlohmann::json;
struct Case {
    std::string name;
    fs::path capture, output;
    Json entry, metadata;
};
struct Input {
    bool batch = false;
    fs::path source;
    std::vector<Case> cases;
};
inline Json read_json(const fs::path &path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("cannot open JSON: " + path.string());
    Json result;
    file >> result;
    return result;
}
inline bool valid_name(const std::string &name) {
    return !name.empty() && name != "." && name != ".." &&
           fs::path(name).filename().string() == name && name.find('/') == std::string::npos &&
           name.find('\\') == std::string::npos;
}
inline fs::path resolve(const fs::path &root, fs::path location) {
    const auto text = location.string();
    if (text.rfind("~/", 0) == 0) {
        const char *home = std::getenv("HOME");
        if (!home)
            throw std::runtime_error("HOME unavailable for capture path");
        location = fs::path(home) / text.substr(2);
    }
    return fs::weakly_canonical(location.is_absolute() ? location : root / location);
}
// Validate all cases, dimensions, input byte counts and output collisions before
// initializing HIP or loading any weights. Unknown entry fields (e.g. target
// labels) are carried through unchanged into the output manifest.
inline Input load(const fs::path &source, const fs::path &output) {
    Input input;
    input.source = fs::absolute(source);
    input.batch = fs::is_regular_file(source);
    Json entries;
    if (input.batch)
        entries = read_json(source).at("cases");
    else
        entries = Json::array({{{"name", "single"}, {"capture", fs::absolute(source).string()}}});
    if (!entries.is_array() || entries.empty())
        throw std::runtime_error("capture manifest has no cases");
    if (input.batch && fs::exists(output / "manifest.json"))
        throw std::runtime_error("batch output already exists");
    std::set<std::string> names;
    for (size_t i = 0; i < entries.size(); ++i) {
        Case item;
        item.entry = entries.at(i);
        item.name = item.entry.value("name", std::to_string(i));
        if (!valid_name(item.name) || !names.insert(item.name).second)
            throw std::runtime_error("invalid or duplicate capture case name: " + item.name);
        item.capture =
            resolve(input.batch ? fs::absolute(source).parent_path() : fs::current_path(),
                    item.entry.at("capture").get<std::string>());
        item.output = fs::absolute(input.batch ? output / item.name : output);
        if (fs::exists(item.output / "metadata.json"))
            throw std::runtime_error("case output already exists: " + item.name);
        item.metadata = read_json(item.capture / "metadata.json");
        const auto &m = item.metadata;
        if (!m.at("forward_success").get<bool>())
            throw std::runtime_error("capture forward failed: " + item.name);
        for (const auto *field :
             {"context_tokens", "target_layers", "embedding_dim", "block_size"}) {
            if (!m.at(field).is_number_integer() ||
                m.at(field).get<int64_t>() < (std::string(field) == "context_tokens" ? 0 : 1))
                throw std::runtime_error("invalid capture dimension: " + std::string(field));
        }
        const int64_t context = m.at("context_tokens"), layers = m.at("target_layers"),
                      width = m.at("embedding_dim"), block = m.at("block_size");
        if (context > 65536 || layers > 64 || width > 65536 || block > 64)
            throw std::runtime_error("capture dimensions exceed diagnostic limits");
        if (m.at("position").get<int64_t>() < context ||
            (item.entry.contains("position") && item.entry.at("position") != m.at("position")))
            throw std::runtime_error("capture position mismatch");
        if (fs::file_size(item.capture / "features.f32") !=
                uint64_t(context) * layers * width * sizeof(float) ||
            fs::file_size(item.capture / "noise.f32") != uint64_t(block) * width * sizeof(float))
            throw std::runtime_error("capture tensor byte count mismatch: " + item.name);
        if (!input.cases.empty()) {
            const auto &first = input.cases.front().metadata;
            for (const auto *field : {"context_tokens", "target_layers", "embedding_dim",
                                      "block_size", "capture_layer_ids"})
                if (m.at(field) != first.at(field))
                    throw std::runtime_error("capture dimensions/feature identity differ: " +
                                             item.name);
            for (const auto *field : {"draft_model", "checkpoint"})
                if (m.at("provenance").at(field) != first.at("provenance").at(field))
                    throw std::runtime_error("capture checkpoint identity differs: " + item.name);
        }
        input.cases.push_back(std::move(item));
    }
    return input;
}
} // namespace ds41_replay
