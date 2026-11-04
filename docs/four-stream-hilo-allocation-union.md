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
