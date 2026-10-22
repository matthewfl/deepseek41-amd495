#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
struct ggml_tensor;
struct ggml_backend;
namespace luce::common {
struct DeepSeek4Weights;
struct DeepSeek4BinaryVocab;
// Fixed conservative shortlist; quality is approximate, BF16 reranking exact.
constexpr int DS41_BINARY_VOCAB_CANDIDATES = 1024;
// Startup ledger reservation, including backend alignment padding.
size_t deepseek4_binary_vocab_reserve(const ggml_tensor * head, ggml_backend * backend);
size_t deepseek4_binary_vocab_reserve(const DeepSeek4Weights & weights);
bool deepseek4_init_binary_vocab(DeepSeek4Weights & weights);
ggml_tensor * deepseek4_binary_vocab_tensor(const DeepSeek4Weights & weights);
void deepseek4_record_vocab_lookup(bool approximate, unsigned lanes);

} // namespace luce::common
