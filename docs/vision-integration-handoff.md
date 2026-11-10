# Vision support: preparation for the next phase

> Historical pre-implementation handoff. Vision work has since resumed; see
> [the current implementation and qualification status](vision.md).

This is a handoff, not an implementation or a claim of working image serving.
The adaptive concurrent server is currently text-only. Performance optimization
remains paused while the user reviews the next direction.

## Existing code and the compatibility gap

The inherited runtime contains JPEG/PNG decoding, image preprocessing, a vision
transformer and projector, image-token spans, and `/v1/chat/completions` parsing
of base64 JPEG/PNG `image_url` parts. These are useful foundations. The adaptive
paged-serving initializer explicitly rejects `--mmproj`, so the current server
cannot simply enable this path with a launch flag.

More importantly, `runtime/src/deepseek4/deepseek4_vision.cpp` validates an older
4096-wide language decoder, 384 image tokens and its own fixed metadata/layout.
Our downloaded V4.1 checkpoint specifies **5120 text dimensions**, **1024 maximum
image tokens**, different preprocessing limits and different marker tensors.
The previous chat estimate of 466M added parameters described the older loader,
not this checkpoint. Its two-GiB scratch reservation is likewise an inherited
budget, not a validated V4.1 peak. These differences must be resolved explicitly;
merely deleting the initializer guard would be incorrect.

## What is already downloaded

A read-only inspection of the local official checkpoint's config, index and
safetensors headers found these BF16 tensors:

| Component | Parameters | Weight bytes |
|---|---:|---:|
| 32-layer vision encoder | 411,842,560 | 823,685,120 |
| 5120-wide aligner/projector | 73,410,560 | 146,821,120 |
| Three image markers | 15,360 | 30,720 |
| **Inspected total** | **485,268,480** | **970,536,960** |

That is about **0.971 GB / 0.904 GiB of BF16 weights**, before allocation alignment,
model-specific routing tensors, scratch, request buffers and image-token KV.
The vision tensors are present in local checkpoint shards, so this inspection
reveals no need to redownload the full model. Preparation does not yet export
or load a qualified V4.1 projector artifact. Matching model revisions and any
image-specific routing tensors still need a complete inventory.

Source inspected: `~/llm-lab/models/DeepSeek-V4.1-Flash-1017/config.json`,
`model.safetensors.index.json` and the indexed tensor headers. The config declares
32 vision layers, width 1024, 16 heads, intermediate width 2816, patch size 14,
downsample ratio 3, `min_pixels=295936` and `max_image_tokens=1024`.

## Proposed implementation sequence, when authorized

1. Establish the exact V4.1 reference contract: preprocessing, token layout,
   marker handling, projector dimensions, positional encoding and image routing.
   Verify against the checkpoint's own model code and numerical reference.
2. Extend server-owned preparation to validate and retain the matching vision
   tensors from the official checkpoint. Keep the server self-contained.
3. Qualify preprocessing and encoder/projector outputs using small CPU/GPU tests
   before involving full-model serving. Keep source-derived limits separate
   from measured scratch peaks.
4. Integrate image spans and embeddings into paged prefill, continuation and
   the concurrent scheduler. Image KV must be reusable like text KV; expert
   version changes must not invalidate it or add per-sequence precision history.
5. Integrate memory ownership and Linux pressure handling. Shared vision weights
   and a bounded encoder arena should reduce the adaptive expert budget, not
   create untracked allocations or allow resident inference state to swap.
   Initially serial encoder execution could bound scratch across requests.
6. Validate image understanding, mixed text/image conversations, multiple images,
   concurrency, prefix identity, cancellation, error handling and text regression.
   Profile only after those features are correct.

The existing HTTP data-URL parser can be reused. Remote URL fetching is a
separate feature and is not required for an initial image-serving implementation.

No vision source changes, downloads, model execution or GPU tests were performed
as part of this handoff. The initial memory estimate must be revisited after the
V4.1 shapes and preprocessing are implemented and measured.
