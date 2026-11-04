# Private BN256 bulk FFN candidate: unqualified

Source preparation only. No compilation, GPU execution, production modification or admission change while the full-server profile owns the GPU. Build with `bench/build_prefill_ffn_bn32.py --geometry bn256`; `--prepare-only` writes private source without compiler/linker/library copies. Existing five qualified DS41 compiler flags remain required for an eventual build. Baseline and stage evidence: `evidence/prefill-16384-mixed-and-stages-2026-11-04/`.

One fixed candidate applies BN256 consistently to every BIG descriptor consumer:

|BIG operation|BM|BN|WTM|WTN|F32 accumulator values/thread|LDS bytes|
|---|---:|---:|---:|---:|---:|---:|
|compact fused GU|64|256|32|64|128|55,296|
|compact down|64|256|32|64|64|46,080|
|native fused GU|32|256|16|64|64|46,080|
|native down|64|256|32|64|64|46,080|

These are source arithmetic, not measured resources; register/spill metadata must be inspected before timing. All use eight waves per workgroup. Native GU adds explicit BM template parameter as in the previous private native-BM128 experiment; native projection already has fixedBM64 and variableBN/WTM/WTN. Output grids match each BM. SMALL remains existing BN64 paths.

Private BIG threshold129 preserves groups1–128 as at most two BN64 tiles. Current `small_tiles=2E+1` is sufficient; threshold193 would need three small tiles and violate that bound. Current `big_tiles=floor(routes*tokens/128)+E+1` conservatively exceeds BN256 requirement. Descriptor builder uses BN_BIG256 and every BIG kernel computes `row0=bounds[e]+tile*256`; there is no partial GU-only reinterpretation. No extra workspace or changed tensor ABI.

The existing compact paired SHORT_A and rolled K16 paths are guarded on DS4/BM128. Extend eligibility only to DS4/BM64/BN256, retaining the entire old BM128 branch. Same condition controls existing launch-bound one-block allowance. This avoids inadvertently switching compiler scheduling when changing tile shape; no arithmetic/K-order/format change. Existing formats/pointers, invalid handling, route weighting, native BF16/FP8 edges, down and combine numerical policy remain intact.

For exactly256 routes/expert, halving BM while doubling BN keeps output area and total WMMA work/workgroup count unchanged. It halves repeated A weight decoding, but doubles B activation tile requests. Compact GU total LDS byte footprint is unchanged; native GU and down LDS increases. Cached B traffic must not be called repeated DRAM traffic without measurement. This is a codec-reuse hypothesis, not a promised2x pipeline speedup.

Future bounded qualification after the server/attention priority window: compile one private MMB TU/relink only; inspect VGPR/LDS/private/spills; compare same immutable executable with baseline/candidate libraries, authentic48native/336compact experts, four4096 versus packed16384, all uniform/hot/disjoint rosters; require full-output bitwise comparison and capture/replay correctness before accepting timing. No autotuning sweep. Production4096-member admission remains unsupported by this diagnostic.
