#include "../../tools/replay_draft_manifest.h"
#include "../../tools/replay_draft_chronology.h"
#include <cassert>
#include <chrono>
#include <iostream>
using namespace ds41_replay;
static void json_file(const fs::path &path, const Json &value) {
    std::ofstream(path) << value.dump();
}
static void zero_file(const fs::path &path, size_t count) {
    std::vector<float> data(count);
    std::ofstream f(path, std::ios::binary);
    f.write((const char *)data.data(), count * sizeof(float));
}
int main() {
    {
        const std::vector<float> previous{0,1,2,3,4,5,6,7};
        const std::vector<float> next{2,3,4,5,6,7,8,9};
        assert(validate_append(previous,100,next,101,4,2)==1);
        for(int position:{100,99,104}) {
            bool rejected=false;
            try {validate_append(previous,100,next,position,4,2);}
            catch(const std::runtime_error &) {rejected=true;}
            assert(rejected);
        }
        auto changed=next;changed[0]=-0.f;
        bool rejected=false;
        try {validate_append(previous,100,changed,101,4,2);}
        catch(const std::runtime_error &) {rejected=true;}
        assert(rejected);
        // Numeric equality is insufficient: signed-zero differences still
        // indicate that the exact captured overlap contract was broken.
        auto zeros=previous;zeros[2]=0.f;auto signed_zero=next;signed_zero[0]=-0.f;
        rejected=false;
        try {validate_append(zeros,100,signed_zero,101,4,2);}
        catch(const std::runtime_error &) {rejected=true;}
        assert(rejected);
    }
    const auto root = fs::temp_directory_path() /
                      ("ds41-replay-manifest-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root / "a");
    fs::create_directories(root / "b");
    const Json metadata = {
        {"forward_success", true},
        {"context_tokens", 2},
        {"target_layers", 3},
        {"embedding_dim", 4},
        {"block_size", 5},
        {"position", 12},
        {"capture_layer_ids", {36, 37, 38}},
        {"provenance", {{"draft_model", "draft.gguf"}, {"checkpoint", "official"}}}};
    for (const auto *name : {"a", "b"}) {
        json_file(root / name / "metadata.json", metadata);
        zero_file(root / name / "features.f32", 24);
        zero_file(root / name / "noise.f32", 20);
    }
    const Json good = {
        {"cases", Json::array({{{"name", "first"}, {"capture", "a"}, {"target_tokens", {1, 2, 3}}},
                               {{"name", "second"}, {"capture", "b"}, {"position", 12}}})}};
    json_file(root / "manifest.json", good);
    auto input = load(root / "manifest.json", root / "output");
    assert(input.batch && input.cases.size() == 2);
    assert(input.cases[0].capture == fs::canonical(root / "a"));
    assert(input.cases[0].output == root / "output/first");
    assert(input.cases[0].entry.at("target_tokens") == Json({1, 2, 3}));
    auto reject = [&](Json value) {
        json_file(root / "manifest.json", value);
        bool failed = false;
        try {
            load(root / "manifest.json", root / "output");
        } catch (const std::exception &) {
            failed = true;
        }
        assert(failed);
    };
    auto bad = good;
    bad["cases"][1]["name"] = "first";
    reject(bad);
    bad = good;
    bad["cases"][0]["name"] = "../escape";
    reject(bad);
    bad = good;
    bad["cases"][0]["position"] = 13;
    reject(bad);
    bad = good;
    bad["cases"] = Json::array();
    reject(bad);
    auto changed = metadata;
    changed["provenance"]["draft_model"] = "other.gguf";
    json_file(root / "b/metadata.json", changed);
    reject(good);
    json_file(root / "b/metadata.json", metadata);
    zero_file(root / "b/noise.f32", 19);
    reject(good);
    auto single = load(root / "a", root / "single");
    assert(!single.batch && single.cases.size() == 1 && single.cases[0].output == root / "single");
    fs::remove_all(root);
    std::cout << "Replay manifest validates independent case identity, labels and paths before GPU "
                 "load\n";
}
