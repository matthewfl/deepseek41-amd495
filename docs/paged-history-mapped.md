# Fragmented paged-history component qualification

The `ds41-gpu-paged-history` random-data fixture passes under GDB on the AMD495.
It compares the existing F32 `get_rows`/concatenation pipeline with direct mapped
F16 compressed/index history. No model weights or full prefill are loaded.

The four cases represent 32K and 64K context, with and without one emitted
compressed row. Physical 128-token pages are shuffled (32 compressed rows per
page at ratio four); logical history includes masked bucket padding. Queries
have 64 attention heads of width 512 and 32 indexer heads of width 128. The raw
128-row history retains an explicitly non-F16-representable transient F32 value.
Emission uses actual F32-to-F16 `set_rows` before both old and new readers.

With streaming disabled (`GGML_CUDA_MLA_STREAM_TOPK=0`), all four original
layout-control cases produce **exact logical top-k IDs and bit-identical attention**
(NMSE and maximum absolute error zero). The scorer also suppresses negative and
out-of-range physical map IDs without changing valid selection or attention.
The latter test is separate from the old baseline: invalid maps must not be
passed to unguarded `get_rows`. Peak live fixture payload is 90,579,456 bytes;
the test asserts a 200 MiB ceiling.

## Timings

Times are HIP-event milliseconds, five iterations after initial execution.
Transport includes compressed/index gathering, casting and concatenation; the
emission case also includes its two required append writes. Pipeline includes
transport, indexer score, top-k and attention. Inputs are already projected:
these are **not complete layer or model inference times**. Substage times need
not sum to whole-pipeline time because they are measured separately.

| Context / append | Path | Transport | Indexer | Top-k | Attention | Pipeline |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K / no | Gathered | 0.362 | 0.099 | 0.054 | 2.025 | 2.730 |
| 32K / no | Mapped | 0 | 0.113 | 0.080 | 2.350 | 2.609 |
| 32K / yes | Gathered | 0.375 | 0.080 | 0.054 | 2.040 | 2.663 |
| 32K / yes | Mapped | 0.017 | 0.112 | 0.046 | 2.367 | 2.621 |
| 64K / no | Gathered | 0.866 | 0.130 | 0.055 | 1.903 | 3.193 |
| 64K / no | Mapped | 0 | 0.173 | 0.053 | 2.191 | 2.562 |
| 64K / yes | Gathered | 0.873 | 0.114 | 0.048 | 1.789 | 3.004 |
| 64K / yes | Mapped | 0.014 | 0.161 | 0.051 | 2.104 | 2.427 |

The mapped path removes most history transport and reduces the 64K pipeline by
about 20% (1.24–1.25× speedup). Its attention and indexer are individually slower
in this probe; the complete 32K benefit is only 1.02–1.05×. These measurements
support the precision/layout change, but do not establish a large model-level
speedup or resolve the separate long-to-short runtime crash.

## Reproduce and evidence

After building matching native libraries, with no model process holding the GPU:

```sh
cmake --build build/server --target ds41-gpu-paged-history -j32
ctest --test-dir build/server -R '^ds41-gpu-paged-history$' --output-on-failure
```

The test runner serializes GPU use with the shared lock. The measured run used
`flock -x ~/.cache/ds41-gpu.lock timeout 120 gdb -batch -ex run
-ex 'thread apply all bt' --args build/server/ds41-gpu-paged-history`.
GDB inferior 1018914 exited normally. Coherent native build revision: `a49be12`.
Evidence directory: `~/.cache/ds41-runs/paged-history-mapped/`:
`build.log`, `oracle-gdb.log`, `fixture-results.json`, and `summary.log`.

## Production direct mapped WMMA qualification

The expanded production test passes 32 cases: two seeds, 32K/64K context,
with/without an actual appended compressed row, and query scales 1, 8, 64 and
512. It includes per-head sinks, nontrivial masks, forward query/inverse output
RoPE and fragmented/padded page maps. Each case first requires exact scalar
layout control with streaming disabled, then explicitly enables the existing
streaming/WMMA controls and requires an actual launch-counter advance and exact
logical top-k. Malformed-index checks return to the exact scalar control.

The production policy rounds Q/K/V and probabilities to F16, accumulates and
returns F32, and retains official weight encodings. Raw F32 values are rounded
inside tile LDS; no persistent compact KV allocation or staging graph is added.
These are bounded random-operator checks, not a universal error bound or a
40-layer model-quality result.

| Query scale | Cases | Maximum NMSE | Maximum absolute error | Maximum error / reference peak | Pipeline ms range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 3.325e-8 | 4.964e-6 | 0.0258% | 0.413–0.583 |
| 8 | 8 | 5.898e-8 | 7.552e-6 | 0.0339% | 0.401–0.580 |
| 64 | 8 | 9.703e-8 | 4.085e-5 | 0.0469% | 0.399–0.542 |
| 512, strongly peaked softmax | 8 | 7.117e-7 | 0.001242 | 0.2900% | 0.403–0.544 |

Acceptance limits were set before running: normal NMSE <=2e-7 and absolute
error <=max(5e-5, 0.002*reference peak); scaled-query stress NMSE <=2e-5 and
absolute error <=0.01*reference peak+1e-5. All pass without changing limits.
The pipeline includes indexer/top-k/attention and any append, not full-layer
projection or FFN. Same-run 64K mapped scalar controls take 2.40–2.46 ms, while
the WMMA pipeline remains below 0.59 ms across all cases. No full-model TPS is
inferred from this result.

GDB inferior 1023301 exits normally against coherent production libraries
including direct mapped WMMA (`03c1bac`), without an overlay. Evidence:
`~/.cache/ds41-runs/paged-wmma/oracle-gdb.log` and `results.json`.

A second complete 32-case run imports the actual `EXECUTOR_DEFAULTS` from
`tools/amd495_defaults.py`, including head groups two and 16 waves. All controls,
dispatch assertions and unchanged numerical limits pass; GDB inferior 1024342
exits normally. The initial run above did not import these defaults and used the
kernel's default head grouping. Production-profile evidence is separately saved
as `oracle-defaults-gdb.log`, `executor-defaults.json` and `defaults-results.json`
in the same `paged-wmma/` directory.
