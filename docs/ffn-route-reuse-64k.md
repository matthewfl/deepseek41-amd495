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
