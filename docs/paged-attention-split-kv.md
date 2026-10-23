# Paged streaming WMMA split-KV prototype

`GGML_CUDA_MLA_STREAM_WMMA_SPLITS=4` or `5` opts small-q paged streaming WMMA into contiguous16-key-tile partitions. Default1 retains existing scheduling. The prototype applies only to headgroup1,waves16,q<=5. Other configurations retain the old kernel. No K/V caching, selection approximation, or precision reduction is introduced: Q/K/probabilities retain the existing F16 boundary; output accumulators, maxima, denominators and stable LSE merge remain F32. Each partition handles the original chronological row sequence and exact map/mask; the sink contributes once in partition0, and inverse RoPE follows the merged output. A guarded denominator makes entirely empty/all-masked no-sink results zero.

Numerical outputs may differ: a partition has its own running maximum before rounding probabilities to F16, and the final F32 reduction is regrouped. Thus this requires meaningful numerical and actual target-quality validation before promotion. Bitwise reproduction is not expected. This file records a prototype, not evidence of qualified model quality or performance.

At q3,64heads,640selected+SWA rows, useful QK+PV is~0.252GFLOP/layer, and headgroup1 reads~7.5MiB latent values across12CTAs. EachCTA serially walks40tiles with6block barriers/tile and16-thread softmax phases. Splitting exposes48/60CTAs, reducing each critical path to10/8tiles while preserving aggregate row work. This makes a>=1.5x speedup plausible; it must be measured including merge.

Scratch is one stream-local existing-pool allocation of `q*heads*parts*514*sizeof(float)`: q3/head64/5parts=1,973,760bytes, q5=3,289,600bytes. The same RAII lifetime as existing split attention keeps it through the queued merge; it does not survive the operator. Admission explicitly reserves max5 for eligible paged small-q nodes even while OFF, allowing quiescent opt-in changes within the admitted envelope. Gathered graph cache keys include the normalized split count, so changed capture configuration cannot reuse an old graph entry. No extra CPU/GPU synchronization is introduced.

Bounded reproducer, caller holds GPU/build lock:

```
flock /home/llm-server/.cache/ds41-gpu.lock python3 tools/check_paged_attention_split.py --reference-build /home/llm-server/ds41-adaptive-runtime/build/server --output build/attention-split
```

The fixture compiles the actual modified HIP TU, verifies dispatch via an internal thread-local counter, and tests q1/2/3/5,ratios1/2,disjoint/shared selections,normal/high scores,sink-dominated and RoPE cases. It compares split1/4/5 against unsplit WMMA and an independent double dot/softmax/PV oracle over the same F16 Q/K boundary (8heads/token,allvisible640rows; oracle cases omit RoPE). Future compressed/raw NaNs must not alter earlier visible outputs. Tiny0/1/16/17/31row cases test empty partitions and sinks absent/present/dominant. Event/wall measurements include graph assembly and merge. No GPU build/run has occurred as of this prototype commit; results will be recorded separately.
