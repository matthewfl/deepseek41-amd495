// Offline diagnostic: replay a captured real draft input without the target.
#include "deepseek4_dspark.h"
#include "ggml-cuda.h"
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
int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: ds41-replay-draft CAPTURE_DIR OUTPUT_DIR\n"
                  << "Use existing LUCE_DS41_DSPARK_REFERENCE_QAT and LUCE_DS41_DSPARK_INPUT_RMS "
                     "flags.\n";
        return 2;
    }
    try {
        const fs::path input(argv[1]), output(argv[2]);
        if (fs::exists(output / "metadata.json"))
            throw std::runtime_error("output already exists");
        nlohmann::json metadata;
        std::ifstream(input / "metadata.json") >> metadata;
        if (!metadata.at("forward_success").get<bool>())
            throw std::runtime_error("capture forward failed");
        const int context = metadata.at("context_tokens"), layers = metadata.at("target_layers"),
                  width = metadata.at("embedding_dim"), block = metadata.at("block_size"),
                  position = metadata.at("position");
        auto features = read(input / "features.f32", size_t(context) * layers * width);
        auto noise = read(input / "noise.f32", size_t(block) * width);
        ggml_backend_t backend = ggml_backend_cuda_init(0);
        if (!backend)
            throw std::runtime_error("GPU backend initialization failed");
        DSparkDrafter draft;
        const std::string artifact = metadata.at("provenance").at("draft_model");
        if (!load_deepseek4_dspark_drafter(artifact, backend, draft, nullptr, context))
            throw std::runtime_error(deepseek4_dspark_last_error());
        if (draft.block_size != block || draft.n_target_layers != layers ||
            draft.core.n_embd != width)
            throw std::runtime_error("artifact dimensions differ from capture");
        // Match HIP serving policy; the raw loader intentionally leaves this unset.
    draft.flash_attention = true;
    std::vector<float> hidden, confidence;
        if (!deepseek4_dspark_draft_forward(backend, draft, noise.data(), features.data(), context,
                                            position, hidden, &confidence))
            throw std::runtime_error("standalone draft forward failed");
        fs::create_directories(output);
        write(output / "hidden.f32", hidden);
        write(output / "confidence_hidden.f32", confidence);
        metadata["replay"] = {{"capture_directory", input.string()},
                              {"reference_qat", std::getenv("LUCE_DS41_DSPARK_REFERENCE_QAT")
                                                    ? std::getenv("LUCE_DS41_DSPARK_REFERENCE_QAT")
                                                    : "unset"},
                              {"input_rms", std::getenv("LUCE_DS41_DSPARK_INPUT_RMS")
                                                ? std::getenv("LUCE_DS41_DSPARK_INPUT_RMS")
                                                : "unset"}};
        std::ofstream(output / "metadata.json") << metadata.dump(2) << '\n';
        deepseek4_release_runtime_graphs(draft.core);
        free_deepseek4_dspark_drafter(draft);
        ggml_backend_free(backend);
    } catch (const std::exception &error) {
        std::cerr << "draft replay: " << error.what() << '\n';
        return 1;
    }
}
