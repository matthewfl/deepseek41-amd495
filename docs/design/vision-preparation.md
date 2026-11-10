# V4.1 vision checkpoint preparation

`tools.prepare_checkpoint.prepare_vision(checkpoint, state)` exports the optional
vision component without loading language tensors or allocating a GPU. The CLI is
`python tools/export_vision_checkpoint.py CHECKPOINT --state STATE`.
Language preparation does not implicitly export vision. The server calls this API
when image support is enabled and passes the returned path as its vision artifact.

The exporter validates the official V4.1 configuration and exact vision tensor
set against safetensors headers, then streams unchanged BF16 payloads. The released
checkpoint contains 266 such tensors totaling 970,536,960 bytes. GGUF dimensions
are reversed as usual; original tensor names and all payload bits are preserved.
There is no quantization, dtype conversion, transpose, or Torch dependency.

Metadata uses `general.architecture=deepseek4_vision`, `general.type=mmproj`,
32-byte alignment, and `deepseek4.vision.schema_version=2`. Model dimensions come
from configuration: 32 blocks, width 1024, 16 heads, intermediate 2816, patch 14,
ratio 3, aligner input 9216 and language width 5120 in the official checkpoint.
Image layout is row-major with start/image/newline/end token types, three learned
marker tensors, and image token ID 129264. Disabled maximum aspect ratio is 0.
Normalization, RoPE layout, exact GELU and bottom/right padding metadata are explicit.

A source identity binds configuration/index hashes, selected shard header hashes,
and shard file identities. Payloads receive per-tensor SHA256 during export.
The separate `ds41-vision-bf16-v1` directory holds `source.json`, `vision.gguf`,
a completed receipt and a manifest. Publication uses the preparation lock, fsync
and atomic rename. A receipt can recover an interrupted publication; reuse checks
the immutable artifact identity and bounded prefix hash. It does not claim to
rehash every source or output payload on every startup. Changed sources select a
new directory; damaged completed artifacts fail rather than silently regenerate.

Language image-routing biases are separate from this artifact. The existing main
converter retains all 40 `layers.L.ffn.gate.bias_vl` tensors as raw F32 using their
original names. Its MTP-only path excludes the three predictor image biases.
The runtime must load the main names when image support is enabled.

Validation uses tiny deterministic safetensors and an independent GGUF reader to
check payload bits, tensor types/dimensions/alignment and schema metadata. Tests
also cover invalid dtype/shape/ranges, missing tensors, path escapes, overlapping
ranges, source changes, corrupt output and publication recovery. No GPU or full
checkpoint payload export is needed for these tests.
