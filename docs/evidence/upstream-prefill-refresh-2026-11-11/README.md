# Bounded upstream refresh after the Q2 controls

Read-only primary-source review. Default HEADs verified through git and the
GitHub API: Lucebox `d972beba3a77b05c11b0961321d1918d26bc2f8e`, Gufo
`0e2de43ec01540079fbec30492b06704796d725e`. Relative to the November6 review,
comparison reports 22 and 55 commits respectively. Gufo's changed-file list hits
the API's 300-file limit, so absence there is not evidence a file is unchanged.
The retained raw API responses and hashes cover these comparisons and four
selected full commit records, not every upstream branch.

[Lucebox 245801f0](https://github.com/Luce-Org/lucebox/commit/245801f0a226bfca08641bb568c38234b85a1344)
changes paged attention V staging and lane exchanges. Its published results are
for another operator/precision mixture and are not our server performance.
The transferable mechanism is paired transposed writes: our current fused64
already stages V transposed, but does so through scalar halfword writes. Its
qualified trace has 640 V halfword stores per working wave across 40 key tiles,
plus 40 validity halfword stores. A private
[paired-store compile control](../fused64-paired-vstore/README.md) now tests that
specific difference without copying Q8/F16 precision changes or adding identity
matrix arithmetic (our consumer has none to remove).

[Gufo 5f9612c3](https://github.com/gufo-org/gufo/commit/5f9612c3b19ab6676b842095bc88bb9b32da5cf0)
fuses single-row HC norm/mix and changes a Q8 HC-expand decode epilogue. Its new
launcher explicitly requires a 4096-wide, four-stream HC row and uses F16
projection weights; the other path consumes Q8 activations. These are not
compatible replacements for the current 5120-wide F32 HC prefill computation.
Its source is useful context but supplies no measured current-prefill gain.
[Gufo cf68c63f](https://github.com/gufo-org/gufo/commit/cf68c63f1e9e370dd6f799dc468ff5bd2b4c2516)
adds layer-step yielding so decoders can run beside a prefill. That is scheduling
fairness, not deletion or sharing of the matrix work across our four prefills.

[Lucebox f6f4082e](https://github.com/Luce-Org/lucebox/commit/f6f4082e1122a641ea0305e90f3dfce339c36cd2)
fixes paged lane source selection and whole-route combination. Our active fresh
prefill benchmark uses private stagers rather than those gathered paged decode
lanes. This review does **not** qualify our separate paged path as unaffected:
our corresponding F16 branch lacks the exact new upstream guard and has its own
stable-decode extension, so its callers/backing need a separate applicability
check before blindly importing the patch. No paged-decode safety claim or
production change is made here.

No repository install, model download, changed power mode or framework benchmark
occurs in this refresh. The paired-store control is the single selected prefill
lead, grounded in the current instruction trace; an upstream headline is not
used as a speed prediction.
