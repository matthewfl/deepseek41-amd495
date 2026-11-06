# One aligned GPU CONCAT control

Private one-TU compile and matched GGML graph controls passed; **no production integration or model load**. Final build81429 and trace/ABBA26748 terminal0; dual flocks released. The dispatch guard remains compile-macro AND environment opt-in. Existing general/noncontiguous/unaligned/dim3/outer-plane and >65535-dim1 paths are untouched.

| Graph backing | Baseline pooled median ms | Candidate pooled median ms | Whole-chain speedup |
|---|---:|---:|---:|
| Actual mandatory provider/native | see summary.json (~5.00) | ~4.76 | ~1.05× |
| Locked mapped graph owner, explicit physical bank ticket | ~18.2 | ~4.94 | ~3.68× |

ABBA comprises four independent GDB processes per backing (baseline,candidate,candidate,baseline), five synchronized complete graph executions per process after warmup. Full raw rows/ranges and pooled medians in summary.json; this is a bounded component control, not sustained whole-server throughput. No thermal causal claim. Both traces use production SDK7.14/runtime flags and identical frozen ring-spans runtime libraries as the prior receipt. Full normalized→concatenated41,943,040-element output oracle bitwise on every run; physical refund passes. Candidate entire graph externally captured and replayed three times, bitwise in both backing arms. No new buffer or precision conversion, source/destination owners unchanged.

## Actual dispatch and ISA

Baseline actual GGML code issues six D2D APIs for three concatenations. Candidate target traces contain zero hipMemcpy APIs and exactly three `concat_outer1_uint4` launches. Resource14VGPR/20SGPR/0LDS/0private/0spills, one128-bit global load and128-bit store in the grid-stride body; no index division or floating arithmetic. Only the current uint4 bytecopy was implemented; no geometry sweep. Existing general `concat_contiguous_flat` has runtime64-bit modulo/division per element despite this special case being a linear copy, motivating the authorized narrow primitive.

Destination is contiguous, dim1, ne2=ne3=1, ne1<=65535; input/output addresses and both input lengths must all be16-byte aligned. Grid capped65535 with grid-stride iteration. Predicate failure uses original code. Construction guarantees concat length sum; every byte is selected from input0 or input1 with no arithmetic. Tests cover the actual F32 D5120,N2048 four-member chain, not arbitrary-backend correctness or untested type geometry claims. Keep initial serving scope narrow/default-off until parent integrates and validates it.

Private shared object interposes only concat operator (plus its existing diagnostic counter); weak inline context stream accessor is emitted with **identical common.cuh hash to current main**, exact current concat compiler definitions and existing context layout. No replacement backend or fake pointer flags. Actual three kernel symbols prove activation. ldd receipt and DSO/codeobject/source hashes retained. First pre-guard run was also positive; final pure-host predicate adds explicit65535 fallback preservation; all final numbers/CSVs were regenerated.

## Scope / recommended next gate

This removes the owner-sensitive synchronous D2D API service demonstrated by82e1205c, while slightly improving native graph time. It does not reduce the nested chain's nine member-equivalent copies or prove production backing. In the real run, packed RMS→RMS→conversion holes sum22.04s, providing a measurable whole-run ceiling to investigate, not an assured22s saving. Need actual serving ownership receipt / bounded actual stager marker validation before a full model performance claim. Direct four-copy packed-buffer construction could separately cut bytes but would retain this API service path unless kernel copied; not implemented. Scores CONT remains source-only/no patch.
