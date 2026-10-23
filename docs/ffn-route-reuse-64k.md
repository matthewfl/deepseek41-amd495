# Typed FFN route reuse at 64K

The eight untimed, continued HTTP diagnostics from
`~/.cache/ds41-runs/decode17-normal-direct-q3-routes/routes/archive/000..007`
contain all 40 layers at q3, positions 65745..65866. Native runtime revision
`db64b4f` includes explicit builder layer identity (the synthetic shared-weight
fixture exposed why pointer identity cannot identify layers). Diagnostics ran
only after cold128 and continued64 timed generations. These nearby windows
are one conversation, not a representative workload distribution.

Reproduce independent raw-ID/weight and histogram checks:

```sh
python3 tools/diagnostics/analyze_ffn_routes.py \
  ~/.cache/ds41-runs/decode17-normal-direct-q3-routes/routes/archive
```

The script checks every layer, q-wide route matrix, active/invalid/zero/duplicate
counts, per-layer and aggregate multiplicity histograms, and payload accounting.
It emits the compact raw summary without copying route arrays into the repository.

| Codec | Active expert slots | Unique expert/window loads | Ideal saved loads | Ideal saving | Pair-only saved loads |
|---|---:|---:|---:|---:|---:|
| Compact16 | 5411 | 4600 | 811 | 14.99% | 702 (12.97%) |
| Native4 | 349 | 229 | 120 | 34.38% | 102 (29.23%) |

Compact expert multiplicities over 320 layer-windows: 3898 occur in one token,
593 in two, 109 in three. Thirty layer-windows have no compact overlap.
Per-window ideal compact savings are 23.92%, 18.41%, 11.67%, 14.37%, 11.08%,
12.17%, 15.27%, 12.74%. Across windows, per-layer averages range 0.8% (layer15)
to 28.2% (layer2).

A conditional dispatch requiring at least one-third ideal load reduction
(the minimum for 1.5x weight-only speedup) admits only 15/320 layer-windows,
representing 4.82% of compact traffic and saving just 1.77% globally. With
pair-only reuse the same threshold admits 3/320, saves 0.33% globally.
A 25% ideal-saving threshold admits 52/320 and saves 4.86% globally.

Even perfect reuse everywhere caps compact weight-only speedup at 1.176x;
pair-only reuse caps it at 1.149x. Applied to the previous ~24ms/round down
measurement, the absolute bandwidth-only savings ceiling is 3.60ms (3.11ms
pair-only), before dispatch, activation loads and computation. Native4 is only
6.06% of these route slots and cannot justify treating its larger reuse fraction
as the dominant path. These measurements reject a 1.5x whole-FFN promise from
route reuse. They do not measure actual memory traffic, cache hits or kernel
speedup; no production dispatch was changed.

## Remaining compact FFN roof and a bounded falsification screen

At D5120/H2304, one expert's compact gate/up payload is 6,082,560 bytes and
its Q2_K down payload is 3,870,720 bytes. Eighteen disjoint q3 routes therefore
require 179,159,040 weight bytes. The committed four-row pipeline measurement
is 1.016ms: 176.3GB/s effective payload rate. The documented nominal 256GB/s
machine bandwidth implies a 0.700ms compulsory-weight floor, or only 1.452x
speedup even after removing every arithmetic/activation/dispatch cost. This
is a roof estimate, not a measured DRAM counter; cache residency can change it.
Actual overlap lowers the traffic floor but adds classification and dispatch
costs; its measured 14.99% ceiling must not be added as an unconditional gain.

The route-expanded F32 input is only 368,640 bytes at q3. Deduplicating its
Q8 quantization cannot explain a material part of the 179MB projection cost.
Hidden Q8 activation is different for each token/expert pair, so equal expert
IDs do not permit reuse of that activation.

Existing ordinary dequantize+rocWMMA/hipBLAS substitutions do not retain the
compact arithmetic: IQ2 performs an integer `dot*ls/8` truncation per 32
values before FP32 scaling and ordered lane accumulation. BF16 GEMM changes
these boundaries. Exact integer matrix instructions would need per32 groups
and expert-wise token tiles padded from1–3 to16 columns. Most captured unique
compact experts (3898/4600) have one token. Previous tiny-M native WMMA was
already substantially slower; no new WMMA implementation is justified by
these routes.

The fastest useful next screen is a model-free, read-only checksum/load floor
with the same separately allocated 30 experts, payload addresses and q2/q3/q5
route geometry as the maintained pipeline fixture. Preserve coalescing and
load every actual encoded byte, remove codebook/dot work, emit checksums to
prevent elimination, alternate against the complete pipeline, and use a
working set exceeding cache. If the load-only time exceeds baseline/1.5, a
1.5x same-payload algorithm is rejected immediately. If it is much smaller,
collect occupancy/cache/VALU counters on the unchanged kernels before
choosing an algorithm. This screen is proposed only; no GPU work or production
change was performed for this audit.
