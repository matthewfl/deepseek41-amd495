Tagged cohort FFN backend, 2026-11-04

This change admits only an explicit cohort operator contract. The graph
constructor must authenticate a typed cohort owner before setting the tag;
tensor shapes alone do not authenticate ownership. No graph constructor or
journal transaction owner is introduced here.

Shared C metadata: `ggml-ds41-ffn-cohort.h`.

- op_params[3]=GGML_DS41_FFN_COHORT_TAG, [4]=global image-row count<=12.
- op_params[2]=first global row. Local row count1..12; first+local<=global.
- src8=contiguousI64[4,local rows] explicit scheduler identities.
- src9=contiguousI64[full journal words,global rows], ALLN post-row images.
- src7 must include both expert count planes and the complete sample tail.
- Model capture geometry5120dimensions/six routes; total routes<=72.
- `ggml_ds41_ffn_cohort_scratch_bytes` supplies exact wide workspace plus expanded
  input/contribution rows; undersized cohort scratch is rejected by support checks.

Untagged operators retain five-row/32-route admission and up to fourN-1 prefix
images. DS41_SAMPLE_MAX_ROWS remains5. The new bounded capture template accepts
12 only for the explicitly tagged complete-image path. It preserves every due
sample in global row order and snapshots the complete journal after every row,
including the final row. It does not use the five-row rotating selection mask.

Actual production operator validation/launch/capture was compiled under private
names in `cohort_ffn_backend_private.cu`; no installed library was rebuilt or
interposed. Model-free fixture5120x256,12rows, mixed nativeFP4/IQ2-Q2 payloads,
nonzero shared output, four distinct request/generation identities, and zero
routing weights. For cadence1 and3:

- All output elements match independent legacyq1 calls bitwise.
- Split5+6+1 cohort operators match unsplit12 numerics and every journal byte.
- All12 cumulative images match a CPU oracle: counts, native counts, counters,
  record selection, identities, positions, epochs, inputs, IDs/weights/formats.
- Prefix/suffix canaries surrounding the image view are intact.
- Legacyfive-row/four-image contract remains admitted and matches the first
  four cohort images plus the fifth-row final journal.
- Missing/unknown tag, missing identities/images/tail, owner-row mismatch,
  N-1image span, first-row overflow and undersized scratch are rejected.

Build both private and fixture source using hipcc -O3 -UNDEBUG -DGGML_USE_HIP
--offload-arch=gfx1151 -std=c++20, include ggml/src and ggml/include, then link
objects against existing libggml/libggml-base/libggml-hip with appropriate
library paths/rpaths. Object files must not remain under -x hip source mode.
Run under flock -w120 ~/.cache/ds41-gpu.lock timeout60s. The fixture exited0;
raw result accompanies this document. No model loaded; runtime <1second.
