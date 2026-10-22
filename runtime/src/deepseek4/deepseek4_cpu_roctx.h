// Private CPU operation scopes. These annotate host execution, never GPU completion.
#pragma once
#include "deepseek4_roctx.h"

namespace luce::common {
inline DeepSeek4RoctxMetadata deepseek4_cpu_roctx_metadata(
        int layer = -1, int expert = -1, int64_t bytes = -1, int64_t work_id = -1) {
    DeepSeek4RoctxMetadata metadata;
    metadata.phase = deepseek4_roctx_current_phase();
    metadata.layer_begin = layer;
    metadata.expert = expert;
    metadata.bytes = bytes;
    metadata.work_id = work_id;
    return metadata;
}
// Reuse the process-cached optional dynamic ROCTX interface and its test seam.
using DeepSeek4CpuRoctxRange = DeepSeek4RoctxRange;
} // namespace luce::common
