#pragma once

// One-shot, explicitly armed diagnostic. This is not an inference cache.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <nlohmann/json.hpp>

namespace ds41_draft_diagnostic {
class Capture {
    std::filesystem::path directory;
    nlohmann::json metadata;
    bool enabled = false;

    template <class T> void write(const char *name, const T *data, size_t count) {
        std::ofstream out(directory / name, std::ios::binary);
        if (count)
            out.write(reinterpret_cast<const char *>(data), count * sizeof(T));
        if (!out)
            throw std::runtime_error(std::string("cannot write ") + name);
    }

  public:
    Capture(const float *features, int context, int layers, int width, const float *noise,
            const int *ids, int block, int position, const std::vector<int> &capture_layers,
            const char *projection_type) {
        const char *path = std::getenv("LUCE_DS41_DRAFT_CAPTURE_DIR");
        if (!path || !*path)
            return;
        directory = path;
        // A successful rename claims this arm even with concurrent sessions.
        std::error_code error;
        std::filesystem::rename(directory / "arm", directory / "claimed", error);
        if (error)
            return;
        try {
            metadata = {{"schema", "ds41-draft-reference-input-v1"},
                        {"position", position},
                        {"seed_token", ids[0]},
                        {"context_tokens", context},
                        {"block_size", block},
                        {"embedding_dim", width},
                        {"target_layers", layers},
                        {"capture_layer_ids", capture_layers},
                        {"main_projection_type", projection_type},
                        {"dtype", "float32-native-endian"},
                        {"features_shape", {context, layers, width}},
                        {"noise_shape", {block, width}},
                        {"hidden_shape", {block, width}}};
            std::ifstream arm(directory / "claimed");
            if (arm.peek() != std::char_traits<char>::eof()) {
                nlohmann::json provenance;
                arm >> provenance;
                metadata["provenance"] = std::move(provenance);
            }
            write("features.f32", features, size_t(context) * layers * width);
            write("noise.f32", noise, size_t(block) * width);
            write("noise_ids.i32", ids, block);
            enabled = true;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[dspark-capture] input capture failed: %s\n", e.what());
        }
    }

    bool active() const { return enabled; }

    void finish(const float *hidden, const float *confidence, size_t count, bool success) {
        if (!enabled)
            return;
        try {
            metadata["forward_success"] = success;
            if (success) {
                write("hidden.f32", hidden, count);
                write("confidence_hidden.f32", confidence, count);
            }
            std::ofstream out(directory / "metadata.json.tmp");
            out << metadata.dump(2) << '\n';
            out.close();
            if (!out)
                throw std::runtime_error("metadata write failed");
            std::filesystem::rename(directory / "metadata.json.tmp", directory / "metadata.json");
            std::fprintf(stderr, "[dspark-capture] complete %s success=%d\n", directory.c_str(),
                         success);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[dspark-capture] output capture failed: %s\n", e.what());
        }
        enabled = false;
    }
};
} // namespace ds41_draft_diagnostic
