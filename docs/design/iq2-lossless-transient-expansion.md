# Lossless transient IQ2 expansion: source assessment

Source-only assessment; no implementation, build, GPU execution or new quantization policy. Priority remains the existing BN256 control on the actual routing roster: it may amortize decoding without a new representation.

## Representation and exactness

`ggml-common.h` defines IQ2_XXS as a two-byte F16 scale plus64 encoded bytes per256 weights. Its256-entry grid contains only unsigned magnitudes8,25,43; the sign code adds the sign. Six signed levels fit losslessly in3bits. This is an alternative storage representation of the SAME weights, not a new quantizer.

The current fused GU decoder in `ggml-cuda/mmb.cu` (`DS41_MMB_IQ2_PREFETCH`, `store_lds`) selects a grid entry and sign-table entry for each eight weights, evaluates `float(scale)*(0.5f+nibble)*0.25f`, multiplies the selected signed magnitude and uses the existing BF16 rounding helper. Any transformed path must reproduce these decoded BF16 values, scale granularity, multiplication order and subsequent ascending-K WMMA order. Precomputing the original per32 F32 scale can remove its evaluation at consumption without introducing a BF16 weight expansion. Exhaustive equivalence remains required, including scale/sign edge cases.

For D5120,H2304, a gate/up pair contains23,592,960 weights:

| Representation | Bytes/256 | GU bytes/expert | Transient21 experts | Transient48 experts |
|---|---:|---:|---:|---:|
| Original IQ2_XXS |66|6,082,560|127,733,760|291,962,880|
| 3bit + original metadata |102|9,400,320|197,406,720|451,215,360|
| 4bit + original metadata |134|12,349,440|259,338,240|592,773,120|
| 3bit + eight F32 per32 scales |128|11,796,480|247,726,080|566,231,040|
| 4bit + eight F32 per32 scales |160|14,745,600|309,657,600|707,788,800|

Original metadata is one F16 scale plus eight4bit subscales (6bytes total). Alignment can increase102→104 and134→136bytes. The F32-scale variants use32 header bytes per256 weights. Baseline resident storage cannot be freed: transformed columns are an additional transient owner, not merely the difference between representations. A one-layer lifetime bounds the owner but does not itself prove it fits the13GiB phase cap. Actual graph/kernel/repack overlap and allocation alignment must be requalified; no capacity, guard, native baseline or activation precision reduction is implied.

## What it does and does not remove

**Repeated weight traffic is not removed.** Every BN128 routed-row tile still reads its selected representation. The observed5.58GB repeated GU+down traffic does not become2.80GB unique traffic merely because packing occurs once. GU reads increase by the representation ratio, and the pack adds original reads plus transformed writes. Q2_K down remains unchanged in this proposal. Route mass in hot experts is not equivalent to their share of encoded bytes or decoded instructions.

The opportunity is removing dependent grid/sign table lookups before each eight-weight expansion. It is not free codec elimination: each consumer must extract3/4bit fields, map three magnitudes, apply sign/scale, and round to BF16. Scalar register mapping using comparisons/selects, or `8+17*i+(i>>1)` for magnitude index0..2, adds VALU instructions relative to byte conversion from a loaded grid. Packed `v_perm_b32` lookup can avoid global tables but still needs packed-code-to-byte-selector construction. Three-bit packets complicate aligned loads or require additional shuffles; four-bit packets naturally hold eight weights in one aligned32bit word. Extra instruction and register pressure could erase the removed dependency latency.

The eight-expert BF16 expansion control was slower despite removing decoding, with roughly7.76x original GU weight bytes; it does not settle this smaller representation. The SOA control (`bb92da7`, measured `76994b9`) only rearranged unchanged encoded bytes and gained about2–3%; it did not test this codec. Early lookup and signed-value LUT controls also differ from transient per-expert expansion. No exact prior test closes this proposal, but existing evidence does not support a2x prediction.

## Conditional bounded discriminator

Only after the known BN256 actual-roster control, consider ONE aligned4bit/original-scale candidate. It is the simplest way to isolate lookup removal without an unaligned3bit-loader confound. Use the saved actual281-active-expert routing histogram, preserving allformat16 source weights and unchanged activation/hidden edges. Transform only a bounded hot subset (21 or48), with disjoint output ownership and unchanged fallback for every other expert; never run the FFN twice.

Before timing, require inverse-code/scale checks, exhaustive decoded BF16 comparison and full GU/operator output equivalence. Account the pack's original reads, writes, descriptor construction, transient allocation and full pipeline time separately and together. Retain source-version leases through the packed execution/capture fence, then retire the one-layer owner. Admission would require the actual producer and kernel-scratch union including this owner; it cannot be inferred from nominal available memory.

This is a possible dependency-control experiment, not an approved production format or an evidence-backed2x improvement. No test or implementation is queued from this assessment.
