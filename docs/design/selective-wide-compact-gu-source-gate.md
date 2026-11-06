# Selective wide compact GU: integration gate

The existing wide compact gate/up (GU) control is a usable implementation option, but it should remain a benchmark rather than become the next production change. Its best measured speedup, transferred optimistically to every compact GU call in the old four-stream trace, saves about 24.42 seconds of 1,054.520 seconds (2.32%). A selective implementation saves less under that same speedup assumption and needs a substantial new workspace owner. This does not lead toward 1,000 fresh-prefill tokens/s.

This is a source-only assessment. No runtime code, descriptors, memory policy, build or GPU experiment was changed for it.

## What has already been demonstrated

The [wide GU evidence](../evidence/iq2-wide-gu/README.md) and [maintained benchmark](../../bench/run_iq2_wide_gu_control.py) compare canonical IQ2_XXS weights and BF16 activations using the original BM128/BN128/WTM32/WTN64 tile and one BM64/BN256/WTM32/WTN64 tile. The latter consumes an expert-contiguous BF16 input slab and scatters into the existing BF16 hidden layout.

| Routes per selected expert | Original GU | Packed GU plus gather | Speedup |
|---:|---:|---:|---:|
| 256 | 5.626240 ms | 4.875000 ms | 1.1541× |
| 512 | 10.532840 ms | 9.382360 ms | 1.1226× |

The eight-expert diagnostic charges the gather. Full hidden outputs match the original and independently expanded BF16 weights bit for bit; all expanded weight words and packed input words were checked. The candidate uses 256 VGPRs, 55,296 bytes LDS and no private memory or scratch instructions. Its 43.30% reduction in measured VALU instruction count is real, but is not a cycle reduction or a 2× runtime result. The evidence does not establish a full mixed-roster operator gain, production capture safety or admission accounting. No prior production integration was found.

The prototype's contiguous loader reads a complete 256-row tile. Its output mask alone does not make an unpadded partial input tile safe. Therefore the smallest defensible integration uses full 256-route prefixes only.

## Minimal integration, if revisited

Retain the existing expert routing, immutable precision snapshot, activation conversion and six-routes-per-token policy. For each compact-format expert with valid gate and up pointers, let `q_e = bounds[e+1] - bounds[e]`, `h_e = floor(q_e / 256)` and `p_e = 256*h_e`. Only these full prefixes enter the wide lane. Cold experts and native-format experts retain their current path.

For example, an expert with 341 routes sends its first 256 routes through one wide tile and leaves its last 85 routes in original BIG tile 2. An expert with 512 routes uses two wide tiles. There is no padded packed tail, new route ordering or precision decision.

The existing BIG and SMALL descriptors must remain intact: native GU, compact down and native down still need their original coverage. Add three pieces of metadata:

- `hot_offsets[E+1]`, the prefix sum of `p_e`, locating each packed expert prefix;
- wide descriptors `(expert, tile256)`, at most `floor(R/256)` entries;
- a filtered copy of the original compact-GU BIG descriptors. For an eligible expert, mask original BIG tiles with `tile128 < 2*h_e`; leave all other entries unchanged.

The original compact-GU SMALL list remains usable because eligible experts already use BIG descriptors. Missing gate/up pointers must keep the original path so the existing missing-weight error contract remains visible. Native format entries must never be filtered.

A device classification/prefix operation can build these arrays without reading route counts back to the host. A gather copies the already-rounded compact BF16 input using the original source IDs into `hot_offsets[e] + tile256*256 + row`. The new GU wrapper reads gate/up pointers from the same immutable table as the current launch, uses the runtime clamp limit, and scatters through original destination IDs. Down projection and route-order combination remain unchanged. All lanes must write disjoint hidden destinations, exactly once per route.

The helper specialization should isolate the packed activation loader rather than modify unrelated native paths. The existing positive depends on eight named packet values and a common LDS base with immediate offsets; a dynamically indexed packet array previously spilled. Its three paired short-A/dynamic-K16 conditions must apply to this specific packed BM64/BN256 case. Numerical equivalence and spill-free resources need rechecking after integration, not assuming that an isolated copied helper proves the production wrapper.

## Workspace and lifetime cost

The shared [bulk layout](../../runtime/deps/llama.cpp/ggml/src/ggml-ds41-bulk.h) defines graph-owned scratch for graph construction and HIP dispatch. Let `R = routes*tokens`, `K = dim`, `E = experts` and `Bmax = floor(R/128)+E+1`. A fixed-capacity implementation adds, with 16-byte alignment for each allocation:

| Allocation | Reserved bytes |
|---|---:|
| Packed BF16 route input | `2*K*R` |
| Packed expert offsets | `4*(E+1)` |
| Wide descriptors | `4*floor(R/256)` |
| Filtered compact-GU BIG descriptors | `4*Bmax` |
| Prefix-scan scratch | Implementation dependent; must also be priced |

At K=5120, six routes and 8192 tokens, the packed slab alone is **480 MiB**. At the current maximum 16384 tokens it is **960 MiB**. Actual packed rows can be fewer, but the graph must reserve a known capacity before device routing runs; using the unknown actual total would require a different allocation/synchronization design. Existing input and hidden buffers have other live payloads and are not free aliases.

Extend this shared layout and its graph-construction allocation, not an unpriced persistent HIP allocation. Admission and capacity plans must see the added owner. Capture uses fixed maximum grids with sentinel descriptors and stable offsets. Packed data, metadata and expert pointer tables must remain attached to the same admitted snapshot/lease through completion, cancellation and replay; no cross-epoch cached metadata is justified. Roster snapshot and histogram diagnostics must consume the updated layout rather than stale offsets.

The existing descriptor builder has a 1024-thread implementation; actual DS41 has 384 experts, while the generic layout accepts up to 4096. A new prefix implementation must respect its supported domain or explicitly fall back, rather than assume one lane per expert always fits.

The principal edit sites would be the shared layout and its allocation in `ggml.c`, the [bulk dispatch](../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb-ds41-bulk.cuh), a narrowly scoped loader/wrapper in `mmb.cu`, and ownership/capture/metadata tests. There is no need for a new model-policy flag or change to expert admission.

## Promotion gates and bounded value

Before promotion, require route-write coverage including 256/341/512 counts, mixed compact/native and missing-pointer cases; packed-input and full BF16 hidden equivalence; input/metadata immutability; resource inspection; capacity/admission checks; snapshot replacement and capture replay/cancellation checks. Then measure the complete operator on actual heavy mixed rosters, charging classification, gather and extra metadata. The existing eight-expert benchmark is a control, not a replacement for that measurement.

In the older trace, compact GU takes 182.924 seconds of 1054.520 seconds. Applying 1.1541× to **all** of it saves 24.42 seconds and moves 497.182 tokens/s to approximately 509 tokens/s. Applying the Q512 rate instead saves about 19.98 seconds. These are optimistic transfers of observed rates, not physical ceilings for all future kernels. The actual hot full-prefix share is not time-weighted in the available evidence; route histograms alone cannot supply it. Additional production overhead may reduce the benefit further. These projections must not be applied directly to a differently scoped newer 573 tokens/s run.

**Decision:** preserve the positive control and this integration recipe, but defer production implementation. Reserving 480 MiB at the 8192-token cohort and qualifying new descriptor/capture ownership for an optimistic 2.32% old-trace gain is a poor next step while a much larger performance gap remains. The source is retained evidence, not a promoted serving path.
