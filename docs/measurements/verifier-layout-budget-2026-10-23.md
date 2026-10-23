# Verifier copy/layout avoidance budget

CPU-only audit of `decode17-q4-arena-kernel-profile/profile/server_kernel_trace.csv`, restricted to the analyzer's verified MONOTONIC cold native-session window and divided by49 recorded speculative rounds. No GPU run or code change.

No concrete redundant-layout operation with >=5ms/round removable cost was identified. Kernel names alone do not identify source tensor ownership or whether an upload is redundant; the kernel-only trace omits host API arguments. In particular, nearly981 ROCclr copies/round are not evidence of repeated weight transfers.

| Family | ms/round |
|---|---:|
| ROCclr copyBuffer | 3.230 |
| BF16 → F32 contiguous conversion | 1.040 |
| F32 → F16 contiguous conversion | .631 |
| F16 → F32 contiguous conversion | .466 |
| F32 → BF16 contiguous conversion | .326 |
| Float concat dimensions0+1 | 1.557 |
| Repeat | 1.221 |
| Arange | .523 |

These are disjoint device-time totals, not a removable critical-path claim. They serve different feature/state/layout consumers. Arange and repeat are already too small for the requested material saving. FFN routed conversions and compact/native preparation are excluded from this recommendation because another agent owns their actual tests.

The largest remaining coherent selection/layout pipeline is indexer top-k: tiled radix1.072ms + radix group merge2.151ms + physical selected-row sort/maps2.105ms =5.328ms/round. `top-k.cu::topk_tiled_block_radix_cuda` already uses bounded4096-column tile selection followed by bounded merge levels, rather than an accidental device-wide argsort. `fattn.cu::ds4_fa_indexed_rows_topk_kernel` then sorts512 selected IDs into ascending physical-row order, applies causal visibility, and builds256-owner offsets/ranks required by the attention consumer. Its owner-rank construction scans the selected list per owner; that is real work but its entire enclosing kernel is only2.105ms/round. Replacing it cannot yield a >=5ms saving.

Fusing score selection with row-order/maps would require a new exact selection implementation preserving stable score ties, causal visibility, selected-ID semantics, and consumer ownership order. Even impossible zero-cost selection/maps removes only5.328ms here; a realistic implementation saves less. This is not a justified high-impact rewrite on current evidence. The major measured budgets remain dense projections and expert arithmetic, not one unnecessary copy or layout pass.
