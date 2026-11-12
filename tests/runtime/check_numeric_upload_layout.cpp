#include "common/numeric_upload_layout.h"
#include <cassert>
#include <limits>
using namespace luce::common;
int main() {
    // Long-history integer gathers, not model weights or allocated test RAM.
    NumericUploadLayout four_streams;
    four_streams.gather = size_t(400000) * 4 * 24;
    four_streams.i32 = 4 * 3136;
    four_streams.i64 = 4 * 40;
    four_streams.reader_bytes = 32768;
    assert(four_streams.bytes() > (size_t(64) << 20));
    assert(four_streams.bytes() < (size_t(256) << 20));
    NumericUploadLayout boundary;
    boundary.gather = (size_t(256) << 20) / 4;
    assert(boundary.bytes() == (size_t(256) << 20));
    ++boundary.gather;
    assert(boundary.bytes() == (size_t(256) << 20) + 4);
    // Metadata sizing for the real 4-slot/460800-context verifier must not
    // inherit an arbitrary 256MiB allocation policy. No RAM is allocated here.
    boundary.gather = size_t(300) << 18;
    assert(boundary.bytes() == (size_t(300) << 20));
    NumericUploadLayout overflow;
    overflow.i64 = std::numeric_limits<size_t>::max();
    bool rejected = false;
    try { (void)overflow.bytes(); } catch (const std::overflow_error &) { rejected = true; }
    assert(rejected);
}
