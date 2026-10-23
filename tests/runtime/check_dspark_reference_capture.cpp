#include "dspark_reference_capture.h"
#include <cassert>
#include <unistd.h>
int main() {
    using ds41_draft_diagnostic::Capture;
    auto dir =
        std::filesystem::temp_directory_path() / ("dspark-capture-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    setenv("LUCE_DS41_DRAFT_CAPTURE_DIR", dir.c_str(), 1);
    float f[6] = {1, 2, 3, 4, 5, 6}, noise[4] = {7, 8, 9, 10};
    int ids[2] = {42, 99};
    {
        Capture c(f, 1, 3, 2, noise, ids, 2, 123, {36, 37, 38}, "mxfp8");
        assert(!c.active());
    }
    std::ofstream(dir / "arm") << "{\"draft_model\":\"official.gguf\"}";
    Capture c(f, 1, 3, 2, noise, ids, 2, 123, {36, 37, 38}, "mxfp8");
    assert(c.active());
    {
        Capture other(f, 1, 3, 2, noise, ids, 2, 123, {36, 37, 38}, "mxfp8");
        assert(!other.active());
    }
    c.finish(noise, noise, 4, true);
    nlohmann::json j;
    std::ifstream(dir / "metadata.json") >> j;
    assert(j["position"] == 123 && j["seed_token"] == 42 && j["forward_success"] == true);
    assert(std::filesystem::file_size(dir / "features.f32") == sizeof(f));
    float actual[6];
    std::ifstream in(dir / "features.f32", std::ios::binary);
    in.read((char *)actual, sizeof(actual));
    for (int i = 0; i < 6; i++)
        assert(actual[i] == f[i]);
    assert(j["provenance"]["draft_model"] == "official.gguf");
    std::filesystem::remove_all(dir);
}
