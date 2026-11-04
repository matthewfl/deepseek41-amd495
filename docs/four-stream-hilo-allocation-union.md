# Optional q12 HILO allocation union

This profile is an allocation proof, not a numerical admission receipt. The
numerical `admitted_cohort_mxfp8_hilo` flag remains false by default. Execution
requires that flag, the independently completed allocation profile, typed q12
cohort inputs, and an exact canonical weight receipt for each selected role.
Missing receipts retain the existing native producer.

The CPU test uses the same native column-projection builder as execution and
an explicitly metadata-only HILO alternative. The latter rejects materialized
inputs and allocating contexts. For each of the four canonical roles it checks
native partition policies 0, 4, 8, 12 and 16, identical contiguous output shapes,
and actual buffer-type allocation sizes. Startup repeats the checks with its
actual backend buffer type; an unsupported alignment or failed comparison does
not publish HILO allocation admission.

| Role | Native F32 temporaries (bytes) | HILO F32 temporaries | Native/HILO nodes | Raw pool request | Cold page charge |
|---|---:|---:|---:|---:|---:|
| Q_B | 3145728 | 1572864 | 5 / 1 | 61440 | 65536 |
| Output B | 491520 | 245760 | 5 / 1 | 393216 | 413696 |
| Shared down | 491520 | 245760 | 5 / 1 | 110592 | 118784 |
| Engram key | 2457600 | 1228800 | 5 / 1 | 294912 | 311296 |

The table uses requested partition width 4, whose native MXFP8 producer uses
8+4 columns. Each native producer owns disjoint projected outputs plus a
nonnegative concatenation allocation. HILO owns one output of the same total
shape and introduces no input allocation or copy. An unpartitioned native
producer has equal output bytes and nodes. Thus replacing any individual
eligible invocation cannot increase the sum of all temporaries or tensor
metadata count. Applying this inequality independently at every invocation
covers arbitrary partial receipt subsets across layers, not only all-or-none
role selection. The test additionally checks all 16 role subsets for each of
those five native partition policies. This argument uses the existing
all-temporaries envelope; it makes no claim about monotonic optimal liveness
packing.

The HILO backend allocates one transient hi/lo buffer, of exactly 4*12*K bytes.
Its largest request is 393216 bytes. The shared pool cold-rounding helper gives
413696 bytes including page charge. A decomposed scratch receipt can take the
maximum of native and HILO transient charges while retaining the native memo
charge. The current startup scalar pool receipt lacks that decomposition, so
production conservatively retains the entire native pool and adds 413696 bytes.
There is one sequential operator scratch request, not one live request per
receipt or layer. This also covers native fallback and any partial role mix.

The established phase-handoff profile retains all prefill host/upload and
metadata charges. Only its kernel pool and execution floor increase 413696:

- Kernel pool: 365191168 bytes.
- Phase execution floor: 7011528704 bytes.
- Total fixed plus execution workspace: 12647223296 bytes.

No 3108-case wide-graph sweep or GPU execution is needed for this compositional
replacement proof. `ds41-mxfp8-hilo-allocation` passed the CPU-only four-shape,
partial-subset, fallback and rejection checks. Numerical quality and performance
qualification remain separate requirements before enabling the execution flag.

The existing experimental q12 opt-in now covers typed widths 8 through12.
The same tiled kernel receives the actual width: input hi/lo allocation and
both read/write row maps use that width, with no semantic padded queries.
Widths1–7 remain on their original native path. CPU allocation admission checks
all 20 role/width combinations and all partial role subsets under the native
partition policies. Each per-invocation replacement remains monotone in output
bytes and node count. Scratch is 4*N*K, so the existing q12 maximum 393216-byte
request and 413696-byte cold-charge union remain valid. Canonical immutable
weight receipts, device checks and the separate numerical opt-in are unchanged.

The real-payload 20-case backend screen passed on gfx1151. Full native NMSE was
at most 7.62e-12, and the independent FP64 sample NMSE at most 8.03e-12. Explicit
HIP graph capture (5 warm and 100 timed replays, events on the backend stream)
measured widths 9–12 speedups of 1.45–1.61x for Q_B, 1.42–1.56x for output B,
1.11–1.31x for shared down and 1.28–1.41x for Engram. At width 8, Q_B/output B
improved about 1.07x, but shared down/Engram regressed to 0.84x/0.89x. Runtime
therefore retains their native single-eight-column producer. The backend and
metadata proof still validate all 20 alternatives. These are isolated matrix
measurements, not an end-to-end serving throughput claim. Exact input payload
hashes, errors and per-width timings are saved in the evidence JSON.
