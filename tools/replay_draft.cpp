// Offline diagnostic: replay a captured real draft input without the target.
#include "deepseek4_dspark.h"
#include "ggml-cuda.h"
#include "replay_draft_manifest.h"
#include <nlohmann/json.hpp>
#include <filesystem>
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
    if (argc != 3) {
        std::cerr
            << "Usage: ds41-replay-draft CAPTURE_DIR_OR_MANIFEST_JSON OUTPUT_DIR\n"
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
        const std::string artifact = first.at("provenance").at("draft_model");
        if (!load_deepseek4_dspark_drafter(artifact, owner.backend, owner.draft, nullptr, context))
            throw std::runtime_error(deepseek4_dspark_last_error());
        owner.loaded = true;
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
            if (!deepseek4_dspark_draft_forward(owner.backend, draft, noise.data(), features.data(),
                                                context, position, hidden, &confidence))
                throw std::runtime_error("standalone draft forward failed: " + item.name);
            fs::create_directories(item.output);
            write(item.output / "hidden.f32", hidden);
            write(item.output / "confidence_hidden.f32", confidence);
            auto metadata = item.metadata;
            metadata["replay"] = {
                {"capture_directory", item.capture.string()},
                {"case_name", item.name},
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
            results.push_back(std::move(result));
            std::cerr << "[draft-replay] case " << item.name << " complete (" << results.size()
                      << '/' << input.cases.size() << ")\n";
        }
        if (input.batch) {
            nlohmann::json manifest = {{"schema", "ds41-draft-native-replay-batch-v1"},
                                       {"source_manifest", input.source.string()},
                                       {"draft_model", artifact},
                                       {"model_loads", 1},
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
