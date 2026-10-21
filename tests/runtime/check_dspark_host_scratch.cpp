#include "deepseek4/dspark_host_scratch.h"
#include <cassert>
#include <vector>
using namespace luce::common;
int main() {
    DSparkHostScratchGeometry geometry{16, 5, 3, 97};
    auto storage = std::make_shared<std::vector<float>>(geometry.values() + 2, -7.f);
    auto scratch = geometry.bind(storage->data() + 1, geometry.bytes(), storage);
    DSparkFloatBuffer hidden;
    hidden.bind(scratch.hidden);
    hidden.resize(80);
    DSparkFloatOutput output(hidden.span());
    output.resize(80);
    std::fill_n(output.data(), 80, 3.f);
    assert(scratch.noise.data()[0] == -7.f && scratch.confidence.data()[0] == -7.f);
    bool failed = false;
    try { output.resize(81); } catch (const std::length_error &) { failed = true; }
    assert(failed && storage->front() == -7.f && storage->back() == -7.f);
    failed = false;
    try { geometry.bind(storage->data(), geometry.bytes() - 1, storage); }
    catch (const std::invalid_argument &) { failed = true; }
    assert(failed);
    failed = false;
    try { DSparkHostScratchGeometry{SIZE_MAX, 5, 3, 97}.bytes(); }
    catch (const std::overflow_error &) { failed = true; }
    assert(failed);
    std::vector<float> legacy;
    DSparkFloatOutput compatibility(legacy);
    compatibility.resize(19);
    assert(legacy.size() == 19);
    storage.reset();
    assert(scratch.owner && hidden.data()[79] == 3.f);
}
