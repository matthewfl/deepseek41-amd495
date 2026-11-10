# Source-aware V4.1 image validation

The old image validator required an independent attention compressor at every
compressed layer and required a rolling index compressor only at ratio 4.
V4.1 instead owns KV at layers 2, 8, 14 and 20. Layers 2–19 use ratio 2;
layers 20–39 use ratio 1. Other layers borrow the source's compressed rows.
Ratio 1 has no gating projection or rolling state. Index keys come directly
from the source's normalized latent, while later index sources supply queries
and head weights without owning another compressed cache.

`deepseek4_validate_image_batch()` now lives in its own translation unit. It
validates source-map lengths/ranges before dereferencing, source ownership and
matching ratios, source-owned compressor state only when needed, shared index
keys and weights, and effective index-source query/projection weights. Legacy
ratio-4 rolling index state remains required on the legacy path. Existing
image token binding, whole-block, mode, router bias, raw cache and hybrid-owner
guards remain intact.

The focused CPU test calls the actual validator with GGML metadata tensors and
all 40 layers/source maps from the official configuration. Reader-owned caches
and ratio-1/index rolling states are deliberately absent. Sparse and admitted
dense modes pass, as does the legacy 4/128 layout. Negative cases cover missing
source states/weights/cache, later index queries, malformed source maps, bad
bias shape, missing raw rows, incorrect tokens, split images and invalid hybrid
ownership. It links the isolated validator and CPU GGML only, with the existing
CPU embedder destructor implementation. No GPU or full graph/model execution.
