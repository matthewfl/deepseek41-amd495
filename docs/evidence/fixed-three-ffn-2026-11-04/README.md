Prototype code/build commands and source hashes refer to experimental commit
`83a3fdf`, with measured evidence recorded in `f2a1e25`. The prototype is not
merged into the main runtime; only this evidence is retained here.

# Private fixed-three compact FFN reuse fixture

CPU/HIP compile/link succeeds. One bounded GPU run after root stopped v6
exited0. All four cases pass bitwise production-wide and q1 comparison, invalid
route handling, scratch canaries and disjoint route ownership.

One candidate: static3-query IQ2/Q2 microtiles. The IQ2 code/grid/sign decode
sits outside three independent accumulators. There is no per-column count
branch, no BN8 descriptor/accumulator array, and every query retains the current
Q8_1 quantization, float accumulation/reduction, SwiGLU and routing arithmetic.
Q2 packed weights similarly feed three query dots with the current per-query
loop/reduction order. Native routes use the unchanged current pipeline.

Only compact experts occurring EXACTLY three times receive a Triple{expert,
slot[3]} descriptor. All other multiplicities retain the one-query path. GPU
metadata construction is included; no host routing readback or assumed reuse
class is used to select dispatch. Its disjoint ownership is explicit:

- Grouped slots have fallbackID=-1. Fallback GU skips these BEFORE any hidden
  output write; it neither recomputes nor zeroes grouped slots.
- Existing Q2 fallback skips negative IDs before reading weights/writing output.
- Triple GU/down write only their three owned route slots.
- Native six-pointer/format selection and projection/hidden quantization stay
  on their current path with the original IDs, so compact ownership is separate.

Fallback launch/skip costs are included in end-to-end timings. There is no
production enablement, config/environment switch, persistent weight expansion,
or change to target/journal/row-owner semantics.

## Fixture coverage

Production5120x2304,12queries,6routes each, independent query inputs, zero routing,
independently allocated expert payloads. Four cases:

1. Compact24experts x3queries (four disjoint topics xthree queries).
2. Same24x3 with two native experts/six native routes.
3. Less reuse:32experts x1 +8x2 +8x3, same72routes, four disjoint topics;
   two native experts/six native routes, matching case2's native fraction.
4. Native24x3 fallback only.

Every route output is checked bitwise against existing production wide AND
independent q1 launches; invalid IDs, scratch canaries and zero routing are also
checked. GPU metadata is copied back to assert each compact route is owned
EXACTLY once across triple/fallback paths, descriptor expert/source membership,
and no native route belongs to a compact triple. Native fallback is not credited
as accelerated triple processing. No6experts x12 substitution is used.

## What the previous rejection actually established

Commit9e8fc47's scalar BN2/4/8 fixture used72x1,3x12+36x1,6x12 atq12; it did
NOT test24x3. It did decode each IQ2 code/grid/sign once outside its column loop,
but used runtime Desc.count/slot[8], per-column uniform guards and dynamic input
addresses. The guards are uniform per CTA, not lane divergence. The native
fraction varied by histogram. All18cases were bitwise correct but regressed;
full-overlap BN4 best was4.092ms versus3.683ms baseline. This rejects that
implementation, not every possible3-row amortization algorithm.

CPU extraction of the original accepted gfx1151 object proves the following
VGPR allocation (all0spills and0private bytes):

| kernel | baseline | BN2 | BN4 | BN8 |
|---|---:|---:|---:|---:|
| IQ2 GU |77|35|45|65|
| Q2 down |45|73|109|181|

Thus GU register pressure was NOT worse in that old prototype; down live-state
inflation was real. Neither source nor metadata proves the measured bottleneck
without execution counters. Final fixed3 metadata: GU91VGPR,down106, fallback
GU77, baseline GU77/down45;0spills/private bytes. Removing dynamic guards alone
does not guarantee low register allocation or a win. Only the bounded real24x3
comparison can qualify or reject this new candidate.

## Reproduce (private binary only)

```sh
hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 \
  -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include \
  tests/runtime/screen_fixed_three_ffn.cu -o ~/.cache/ds41-runs/fixed-three-ffn
```

AFTER root explicitly releases the server/GPU window:

```sh
flock -w120 ~/.cache/ds41-gpu.lock timeout 90s ~/.cache/ds41-runs/fixed-three-ffn --fixed-three
```

Nine alternating baseline/candidate samples, discard first2, median of7;
grouping, quantization, fallback launches and all native processing included.
No GPU work was performed while v6 held the reservation.

## Measured bounded result

Source83a3fdf, gfx1151, one invocation under the shared exclusive GPU lock.

| routing / formats | current whole ms | fixed3 whole ms | speedup |
|---|---:|---:|---:|
|24x3 compact|4.417442|2.955881|1.494x|
|24x3 mixed, two native experts|4.654920|3.347760|1.390x|
|32x1+8x2+8x3 mixed|4.932160|4.651641|1.060x|
|24x3 native fallback|9.324880|9.406001|0.991x|

These are complete GU+activation+down pipeline timings with metadata, quantization,
fallback and native processing included. This fixture does not measure component
timings; none are inferred. The compact saving is1.461561ms/layer; repeated over
40 target layers that is58.46ms, a synthetic projection rather than a measured
whole-model gain. Mixed saving is1.307160ms/layer. Less-reuse gain is small and
native fallback regresses slightly. This qualifies the specific realistic24x3
algorithm for review, not default production enablement or a serving TPS claim.

Raw stdout is results.log. The native-only case shows metadata/empty-launch cost
is included. No production library was changed and no full model was loaded.
