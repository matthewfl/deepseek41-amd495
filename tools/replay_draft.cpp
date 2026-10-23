// Offline diagnostic: replay a captured real draft input without the target.
#include "deepseek4_dspark.h"
#include "ggml-cuda.h"
#include "replay_draft_manifest.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace luce::common;
namespace fs = std::filesystem;

static std::vector<float> read(const fs::path &path, size_t count) {
    if (fs::file_size(path) != count * sizeof(float))
        throw std::runtime_error("unexpected capture length: " + path.string());
    std::vector<float> values(count);
    std::ifstream stream(path, std::ios::binary);
    stream.read(reinterpret_cast<char *>(values.data()), count * sizeof(float));
    if (!stream)
        throw std::runtime_error("failed reading " + path.string());
    return values;
}
static void write(const fs::path &path, const std::vector<float> &values) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    if (!stream)
        throw std::runtime_error("failed writing " + path.string());
}
static const char *environment(const char *name) {
    const char *value = std::getenv(name);
    return value ? value : "unset";
}

struct NativeDraft {
    ggml_backend_t backend = nullptr;
    DSparkDrafter draft;
    bool loaded = false;
    ~NativeDraft() {
        if (loaded) {
            reset_deepseek4_dspark_runtime_cache();
            deepseek4_release_runtime_graphs(draft.core);
            free_deepseek4_dspark_drafter(draft);
        }
        if (backend)
            ggml_backend_free(backend);
    }
};

int main(int argc, char **argv) {
    if (argc != 3 && !(argc == 5 && std::string(argv[3]) == "--draft")) {
        std::cerr
            << "Usage: ds41-replay-draft CAPTURE_DIR_OR_MANIFEST_JSON OUTPUT_DIR [--draft ALTERNATE.gguf]\n"
            << "Use existing REFERENCE_LINEAR, REFERENCE_QAT and INPUT_RMS numerical flags.\n";
        return 2;
    }
    try {
        const fs::path output(argv[2]);
        auto input = ds41_replay::load(argv[1], output);
        const auto &first = input.cases.front().metadata;
        const int context = first.at("context_tokens"), layers = first.at("target_layers"),
                  width = first.at("embedding_dim"), block = first.at("block_size");
        NativeDraft owner;
        owner.backend = ggml_backend_cuda_init(0);
        if (!owner.backend)
            throw std::runtime_error("GPU backend initialization failed");
        const std::string recorded_artifact = first.at("provenance").at("draft_model");
        const std::string artifact = argc == 5 ? argv[4] : recorded_artifact;
        if (!fs::is_regular_file(artifact))
            throw std::runtime_error("draft artifact does not exist");
        const auto load_begin = std::chrono::steady_clock::now();
        if (!load_deepseek4_dspark_drafter(artifact, owner.backend, owner.draft, nullptr, context))
            throw std::runtime_error(deepseek4_dspark_last_error());
        owner.loaded = true;
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-load_begin).count();
        auto &draft = owner.draft;
        if (draft.block_size != block || draft.n_target_layers != layers ||
            draft.core.n_embd != width)
            throw std::runtime_error("artifact dimensions differ from capture");
        draft.flash_attention = true; // Match serving's post-loader HIP policy.
        nlohmann::json results = nlohmann::json::array();
        for (const auto &item : input.cases) {
            // Cases may come from different requests/positions. Reset numerical
            // graph/KV cache state, but retain the one loaded checkpoint.
            reset_deepseek4_dspark_runtime_cache();
            auto features = read(item.capture / "features.f32", size_t(context) * layers * width);
            auto noise = read(item.capture / "noise.f32", size_t(block) * width);
            std::vector<float> hidden, confidence;
            const int position = item.metadata.at("position");
            const auto forward_begin = std::chrono::steady_clock::now();
            if (!deepseek4_dspark_draft_forward(owner.backend, draft, noise.data(), features.data(),
                                                context, position, hidden, &confidence))
                throw std::runtime_error("standalone draft forward failed: " + item.name);
            const double forward_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-forward_begin).count();
            // A second identical input isolates warmed graph execution from
            // construction. Full feature uploads remain in this measurement.
            std::vector<float> warm_hidden, warm_confidence;
            const auto warm_begin = std::chrono::steady_clock::now();
            if (!deepseek4_dspark_draft_forward(owner.backend, draft, noise.data(), features.data(),
                                                context, position, warm_hidden, &warm_confidence))
                throw std::runtime_error("warmed standalone draft forward failed: " + item.name);
            const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-warm_begin).count();
            if (warm_hidden != hidden || warm_confidence != confidence)
                throw std::runtime_error("identical replay changed outputs: " + item.name);
            fs::create_directories(item.output);
            write(item.output / "hidden.f32", hidden);
            write(item.output / "confidence_hidden.f32", confidence);
            auto metadata = item.metadata;
            metadata["replay"] = {
                {"capture_directory", item.capture.string()},
                {"case_name", item.name},
                {"recorded_draft_model", recorded_artifact},
                {"effective_draft_model", artifact},
                {"artifact_override", argc == 5},
                {"forward_wall_s", forward_s},
                {"warm_forward_wall_s", warm_s},
                {"identical_warm_output", true},
                {"timing_includes_graph_initialization", true},
                {"reference_linear", environment("LUCE_DS41_DSPARK_REFERENCE_LINEAR")},
                {"reference_qat", environment("LUCE_DS41_DSPARK_REFERENCE_QAT")},
                {"input_rms", environment("LUCE_DS41_DSPARK_INPUT_RMS")}};
            std::ofstream saved(item.output / "metadata.json");
            saved << metadata.dump(2) << '\n';
            saved.close();
            if (!saved)
                throw std::runtime_error("case metadata write failed");
            auto result = item.entry;
            result["name"] = item.name;
            result["capture"] = item.capture.string();
            result["output"] = item.output.string();
            result["position"] = position;
            result["forward_wall_s"] = forward_s;
            result["warm_forward_wall_s"] = warm_s;
            results.push_back(std::move(result));
            std::cerr << "[draft-replay] case " << item.name << " complete (" << results.size()
                      << '/' << input.cases.size() << ")\n";
        }
        if (input.batch) {
            nlohmann::json manifest = {{"schema", "ds41-draft-native-replay-batch-v1"},
                                       {"source_manifest", input.source.string()},
                                       {"draft_model", artifact},
                                       {"model_loads", 1},
                                       {"load_wall_s", load_s},
                                       {"recorded_draft_model", recorded_artifact},
                                       {"artifact_override", argc == 5},
                                       {"cases", results}};
            std::ofstream saved(output / "manifest.json");
            saved << manifest.dump(2) << '\n';
            saved.close();
            if (!saved)
                throw std::runtime_error("batch manifest write failed");
        }
    } catch (const std::exception &error) {
        std::cerr << "draft replay: " << error.what() << '\n';
        return 1;
    }
}
