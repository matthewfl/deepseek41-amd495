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

All four cases produce **exact logical top-k IDs and bit-identical attention**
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
