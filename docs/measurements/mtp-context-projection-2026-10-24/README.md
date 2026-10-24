# Full versus chunked MTP context projection

A selected-weight diagnostic completed successfully for actual captured cold000
and cold042 features. It loads only `dflash.fc`, its norm, and three context KV
matrices/norms from the native MTP artifact. No full MTP or target is loaded and
no production code changes. Each 128-row input is evaluated whole, then in
independent chunks of one, two and three rows. This is projection math, not a
session-cache, proposal-quality or serving-performance qualification.

The graph reproduces reference-linear BF16 input/output rounding, FP8 QAT,
weighted RMS normalization, absolute-position tail RoPE and final QAT. QAT is
active under reference-linear mode even with reference-QAT disabled. Every tap,
including view backing tensors, is preserved until readback. The shared production
RMS helper widens BF16 affine vectors to F32. The adjacent JSON contains each
stage comparison and sampled dot references.

| Stage, cold042 | Chunk versus full relative L2 | Different values |
| --- | ---: | ---: |
| FC input after QAT | 0 | 0 / 1,966,080 |
| FC output after explicit BF16 boundary | 0.00006790 | 255 / 655,360 |
| Main norm after BF16 boundary | 0.00009794 | 309 / 655,360 |
| KV input after QAT | 0.00037631 | 16 / 655,360 |
| Layer0 context KV after RoPE, before QAT | 0.00037380 | 701 / 65,536 |
| Layer0 context KV after QAT | 0.00163766 | 80 / 65,536 |
| Layer1 context KV after QAT | 0.00127209 | 85 / 65,536 |
| Layer2 context KV after QAT | 0.00152482 | 148 / 65,536 |

All three chunk sizes have the same reported differences. Cold000 is similar:
FC BF16 relative L2 0.00007134 and final per-layer KV QAT relative L2
0.00153660–0.00162899. Shape-dependent reduction and threshold crossing are
therefore observable without any persistent cache. This does **not** establish
that they explain the previously observed 0.274 final-hidden relative L2 or
cold042 proposal mismatch. No stale-cache defect or quality improvement is
established by this test.

The wide vendor path already returns BF16-rounded results in F32 storage; the
narrow native GEMV returns F32 before the graph's explicit BF16 boundary.
Comparing their raw outputs to one F32 oracle would mix different boundaries.
For 48 sampled dots per matrix (16 output rows at input columns0/63/127), F64
summation of exact-decoded weights and actual QAT inputs is rounded to F32, and
also to BF16 for the wide-output comparison. Wide outputs match the BF16-rounded
oracle exactly on all sampled dots in both cases. Narrow outputs match their
own-input F32 oracle with relative L2 2.40e-8–6.44e-8 and maximum absolute error
1.91e-6. These samples do not cover every BF16 tie or accumulated error. The
KV same-input oracle is explicitly distinguished from upstream input changes.
Neither path is declared globally more accurate.

Reproduce against an existing stable native build, with no concurrent mutation
of its libraries:

```sh
python3 tools/check_mtp_context_projection.py NATIVE_MTP.gguf CAPTURE_DIR OUTPUT_DIR \
  --build /home/llm-server/ds41-adaptive-runtime/build/server
```

The helper holds the campaign flock separately for its one-TU CPU build and GPU
run. The tested manual compile uses the same include/library/rpath options.
Runtime is under one second per capture on this machine; this is not a proposer
latency measurement. Original records are at
`~/.cache/ds41-runs/verify17-context-projection/`. The next independent check is
chronological projected-cache replay with feature-overlap validation; its initial
128-row projection still cannot reconstruct unknown earlier serving history.
