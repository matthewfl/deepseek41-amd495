# Exact top512 existing-library screen

2026-10-24, gfx1151 / ROCm installed headers, model-free. No production change.

rocPRIM segmented descending radix sort is correct but substantially slower than
current selection. The full pipeline includes key packing, stable sorting,
512-ID extraction, and the unchanged production physical-row/owner-map kernel.
The baseline includes actual linked production top-k and that same map kernel.
At q3, random scores:

| Columns | Production ms | Library ms | Library / production |
| --- | ---: | ---: | ---: |
| 32768 | 0.060340 | 0.216924 | 3.60 |
| 65536 | 0.082944 | 0.403132 | 4.86 |

All 30 cases (32K/64K, q1..5, random/tied/special values) passed exact selected-ID
comparison against both production and an independent CPU stable raw-bit-key
oracle. Signed zero, infinities and positive/negative NaNs are covered; float
comparison is deliberately avoided because existing top-k orders transformed
float bits. Physical-map valid rows, counts, owner offsets and ranks match
exactly, including the final causal boundary. The maximum candidate allocation
is 7,874,840 bytes at 64K q5, including full key/value buffers and rocPRIM scratch;
capacity is not the reason for rejection. Sorting the entire row is excessive.

Each reported value is the median of five trials, ten complete pipelines per
trial, alternating A/B order, with HIP events on the **production backend stream**.
Allocations, uploads, CPU oracle and temporary-storage query are outside timing.
An initial default-stream fixture was discarded because it did not order the
production nonblocking stream correctly. These measurements use the corrected
single-stream fixture. They are component diagnostics, not model throughput.

`rocprim::partial_sort_copy` is not a replay-safe alternative in the installed
implementation: `device/detail/device_nth_element.hpp:695-701` copies a device
partition count to the host and synchronizes the stream. hipCUB exposes radix
sorting/select primitives but no device top-k primitive avoiding this issue.
No library substitution is proposed, and no parameter sweep followed rejection.

Raw measurements: [results.csv](evidence/top512-library/results.csv).
Reproduce using an already built native root (the driver reuses its compile
flags and libraries read-only, writing only this worktree's `build/top512`):

```sh
flock /home/llm-server/.cache/ds41-gpu.lock \
  python3 tools/diagnostics/screen_top512_library.py
```

Set `DS41_NATIVE_ROOT` if the native root is elsewhere. The driver requires the
existing `ds41-gpu-eager-replay` compile-command and link recipe. It does not
build or mutate the native root. GPU execution is capped at 30 seconds.
