#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace luce::common {
// Serialized slot-state images after target rows 1..N-1. Storage is admitted,
// pinned and GPU-addressable; its owner survives every graph referencing it.
// Each image has the exact deepseek4_paged_prefix_save serialization layout.
struct DeepSeek4PagedPrefixSnapshots {
    unsigned char *data = nullptr;
    unsigned char *device_data = nullptr;
    size_t bytes = 0;
    size_t stride = 0;
    size_t state_bytes = 0;
    uint32_t prefixes = 0;
    std::shared_ptr<void> owner;
    // Distinct learning journal images, layer-major then accepted prefix.
    unsigned char *journal_data = nullptr;
    unsigned char *journal_device_data = nullptr;
    size_t journal_layer_bytes = 0;
    size_t journal_layers = 0;
    size_t journal_prefixes = 0;
};
} // namespace luce::common
