# Model-free Engram graph split mechanics

This fixture passes q1–5 original-whole-graph versus prefix/wait/upload/suffix
bitexact comparisons on changed inputs. It uses one ORIGINAL gallocr allocation,
actual Engram apply, a Q4_K matrix prefix requiring real arena scratch, native
MXFP8 Engram projection, and the production paged rollback helper. The split is
computed once from key dependencies, not a fixed node index. Original output
addresses remain unchanged. A strong resident proof survives prefix submission,
a delayed reader and suffix completion; a failed reader after prefix mutation
drains and restores byte-identical slot state with the actual rollback helper.

The graph is deliberately SCALED: D256, HC4, key width256, four matrix products,
one Engram apply. It is not a real64K/40-layer target graph or a serving forecast.
Its derived cut is14 of37 GGML nodes; the suffix captures20 HIP nodes. Across
q1–5 the final run records5 captures,10 replays,5 warmups, zero fallbacks. Original
GGML tensor storage remains fixed while slice arena plans differ:

| q | Prefix transient/retained bytes | Suffix transient/retained | Prefix stream event span ms |
|---|---:|---:|---:|
|1|0/16384|0/0|0.188000|
|2|0/16384|0/0|0.204121|
|3|0/16384|0/0|0.236000|
|4|24576/32768|0/0|0.093761|
|5|28672/32768|0/0|0.236360|

Event spans are single diagnostic samples including stream host gaps, not pure
kernel execution sums. A synthetic3ms reader delay tests the boundary, not real
NVMe latency. This fixture does not prove full target journals, slot reservations,
partial acceptance or all production failure paths; those remain required for
any production split integration. It uses caller-owned fixture rollback storage
and a trivial proof for independently owned random tensors, not an authenticated
adaptive roster. No production callsite is changed.

The initial fixture used generic F16 projection and correctly failed slice pool
qualification BEFORE GPU graph mutation. The corrected fixture uses the native
MXFP8 branch covered by current arena sizing. No backend guard was loosened.
Both corrected runs completed exit0; only the final event-timed run is committed
as evidence. First failed stderr remains in the isolated worktree build directory.

Reproduce with the maintained target after integrating the source leaf:

```sh
flock ~/.cache/ds41-gpu.lock cmake --build build/server --target ds41-gpu-engram-graph-split -j32
python3 tools/run_gpu_test.py \
  build/server/ds41-gpu-engram-graph-split
```

Actual testing compiled one isolated TU with existing root native definitions
and linked read-only native libraries under the shared lock; no shared library
was rebuilt. Raw output is in [evidence/engram-prefix-fixture](evidence/engram-prefix-fixture/run.log).
