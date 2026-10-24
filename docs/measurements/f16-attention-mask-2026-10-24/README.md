# Preserve consecutive attention masks in F16

The q2–q5 mapped-attention builder now concatenates already-rounded F16 lane masks directly, padding only with exact F16 negative infinity. It preserves each lane’s mapped compressed extent, rather than a potentially padded allocation length. Query, key, selection, masking order, attention arithmetic and rollback behavior are unchanged. No new GPU kernel is introduced.

The maintained paged-attention fixture uses the same helper and compares every assembled mask byte with its independently prepared canonical F16 mask. All 144 cases passed: q2–q5, 32K/64K, compression ratios 1/2/4, overlap 0/50/100, two seeds. Existing exact union-reference outputs, cropped-reference bounds and every future-raw/compressed isolation check passed.

A four-case diagnostic compares the old F32 mask assembly with the new F16 path, including the same attention operation, 100 warm iterations per path. All masks and outputs were bit-exact. Event times in ms:

| q | ratio | Old | New | Difference |
| --- | --- | ---: | ---: | ---: |
| 2 | 1 | .386555 | .371388 | .015167 |
| 2 | 2 | .382335 | .372851 | .009484 |
| 3 | 1 | .446958 | .425877 | .021081 |
| 3 | 2 | .427243 | .411252 | .015991 |

These warm isolated full-pipeline differences are modest; multiplying them by 40 layers is only a component scenario, not measured end-to-end savings. Native target transaction and metadata/admission fixtures must be rerun after integration.

Executed source in the linear17 worktree, linking the current root backend libraries read-only. Artifact directory: `/home/llm-server/.cache/ds41-runs/f16-mask-assembly-v1`. Exact compile/link arguments are in build-provenance.json. Run the existing `ds41-gpu-paged-attention-batch` target normally for full coverage, or with `DS41_F16_MASK_SCREEN=1` for the four-case old/new screen; serialize build and execution with `/home/llm-server/.cache/ds41-gpu.lock`. No model weights were loaded.
