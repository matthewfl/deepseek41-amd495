# Full128K materialization/ownership audit

Source/profile-only; no build, GPU test or implementation. Completed four-fresh128K instrumented wall1350.421419s,388.240287TPS. At1000TPS required wall524.288s, reduction826.133s. These are this128K workload's observations, not extrapolated16K fractions.

|Measured family/kernel|Summed kernel seconds|Scope|
|---|---:|---|
|conversion total|72.300558|All classified conversion kernels|
|F32→BF16 vector|34.204140|76943 calls, multiple roles/shapes|
|MXFP8→BF16 weight decode|19.212927|68111 calls, multiple projections|
|BF16→F32 vector|14.969601|76147 calls, multiple projections|
|HC total|39.773565|Not including HC's F32 GEMM35.527s counted dense|
|HC post vec4|17.054497|10440 calls|
|HC collapse|10.547029|10768 calls|
|HC premix|9.606216|10688 calls|
|normalization total|28.512300|Different operands/reductions, not one redundant norm|
|copy/fill total|27.238607|Includes801524 copyBuffer calls15.880235s and scalar copies8.813739s|
|GPU-uncovered wall|195.216307|No traced kernel interval; NOT proven removable CPU overhead|

Conversion+HC+norm+copy=167.825031s,12.43%wall. Even deleting every one of these kernels and every uncovered interval gives theoretical wall987.380081s,530.99TPS (1.368×), before accounting for necessary work/overlap/trace effects. Therefore this audit cannot identify a2× end-to-end solution from materialization alone. Norm/HC are computations, not just copies. The strict all-elimination bounds below intentionally overstate achievable savings.

## 1. Transaction-scoped reusable exact representations

`ggml-cuda.cu:2665–2705` allocates/decodes each MXFP8 matrix, converts each F32 activation, GEMMs, then promotes BF16 output, per operation. Four separate member prepare graphs reuse canonical immutable layer weights but not these scratch representations. Packed shared gate/up/down likewise separately convert their inputs; gate/up share the same F32 input. Q_A/KV and other same-source projections may share rounded input, but norm outputs, slices and indexer precision paths must be distinguished by tensor identity/strides/version, not just shape.

A layer/version-lease-scoped decoded BF16 owner and graph-node-scoped rounded-activation owner could remove repeated conversions without altering precision. This is *not* changing graph F32 storage to BF16: every F32 consumer still needs the exact current F32 value; retain BF16 shadow only where it equals the conversion already performed. Invalidation must bind canonical tensor/data/shape/version and completion fence; cancellation retires it safely. Existing qwen-only BF16 shadow machinery at3919 does not qualify MXFP8/DS41 shapes automatically.

Measured maximum target is the72.30s conversion class; only19.21s is weight decode and maximum four-member weight-decode reuse saves at most14.41s if all decode were fourfold (it is not: shared packed matrices and tails differ). Activation conversion upper bound34.20s, promotion14.97s, but no complete elimination is justified. A Q_B decoded owner alone is83.886MB; outputB83.886MB, groupedoutputA67.109MB, Q_A13.107MB, KV5.243MB: about253.33MB layer attention owners before alignment, plus Engram314.573MB on its layers. These must coexist with the admission proof, not be treated as allocation-free caches. Whole-model permanent BF16 expansion is outside this proposal. At current admission pressure this may trade saved conversion for unacceptable peak ownership. The existing measured Q_B conversion packet costs3.273ms versus6.598ms GEMM in the model-free control; serving aggregate savings cannot be inferred from that one packet.

## 2. Boundary ownership/aliases instead of graph-to-graph copies

`deepseek4_finish_adaptive_prefill_layer` at graph.cpp15880–15929 fences packed FFN/capture, builds HC-post, copies FFN output to post.block_out and split to post.split, computes HC-post, copies its result to canonical band residual, then fences again. The residual copy is already conditionally skipped when data aliases. These explicit transactions exist to keep reproducible graph arenas retireable between members and preserve canonical residual/capture/journal authority. Device-resident does not mean no copy.

An explicit external-input/output binding could let HC-post consume the immutable packed output slice and retained split directly, and write the canonical residual owner. Required lifetime: packed FFN outputs and capture completion remain valid until post completes; the next member cannot overwrite the arena early; cancellation must restore canonical state. This can remove copy work and some submission/arena churn without recomputing FFN. It cannot remove attention/KV chronology or indiscriminately remove synchronization needed for graph retirement. Maximum GPU target is27.239s all copy/fill,2.02%wall; actual attributable boundary subset is not yet classified and necessarily smaller. Uncovered195.216s is a separate measurement problem, not an additive promised host saving. High call count suggests a future host-API/marker attribution, not proof of a195s CPU bottleneck.

## 3. HC post/collapse/normalized representation fused with exact intermediate values

`ds4-hc.cu:398` post computes four F32 HC streams with explicit rounded multiply/FMA; at631 collapse separately reads those streams and uses fixed contraction-off reduction `(v0+v2)+(v1+v3)`. Subsequent RMS normalization rereads collapsed F32. A bulk fused producer could retain the four computed F32 values, write canonical HC streams (needed by later HC coefficient GEMM), compute exactly the same collapse, then produce the projection norm/rounded shadow with identical reduction order. It must not algebraically distribute collapse into post or change FMA/contraction/RMS reduction order. Existing boundary fusion comments at665 describe a six-operation small-token path; its F16/MMVF coefficient arithmetic is NOT interchangeable with actual2048-row F32 HC GEMM. Reusing that kernel blindly changes the computation/parallelism contract.

Post17.054s+collapse10.547s=27.602s; including *all*28.512s norm gives absolute56.114s upper bound4.16%wall, and achievable savings are lower because post/normalization still execute and not all norms belong here. HC coefficient F32 GEMM35.527s remains real arithmetic on different inputs; this fusion does not remove it. Required exact fixture must include full F32 HC planes, collapsed output, norm output and downstream/top-K/journal state, not only final logits tolerance.

## Decision

These are structural redundancies with explicit ownership/precision constraints, not new tile tuning. None supports a2× global claim. The largest unresolved architectural question remains the195.216s uncovered intervals plus broad FFN/dense/attention execution budgets, where timing needs phase/API closure before assigning CPU or scheduling causes. Prioritize a selected-band host/API/graph-owner attribution to distinguish allocator/retirement/submission gaps from SDK overhead; do not implement a cache/fusion based only on the all-elimination ceilings. No additional model-free uniform microbenchmark can establish that full-engine gap.
