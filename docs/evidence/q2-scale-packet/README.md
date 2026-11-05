# Q2 scale packet: waits removed, no substantial whole-FFN gain established

The existing [actual Q2 ATT](../q2-register-att/README.md) identifies four repeating pre-WMMA waits after two scale-byte loads and their immediate assembly. This bounded control loads one aligned 32-bit scale word and defers byte selection to the decoder after current matrix work. The scale field has16 bytes; all selected aligned words remain within it. Quantization, BF16 boundaries, geometry, route order and WMMA accumulation order are unchanged.

`bench/prepare_q2_scale_packet.py` freezes the old qualified actual-roster fixture and installs the **scratch-free SSA helper in both arms**. Thus the baseline is not the earlier scratch-bearing kernel. The candidate changes only scale packet loads/extraction. The source/oracle hashes and exact build commands are retained. The first compile rejected a copied fixed-vector static assertion in unrelated BM384 instantiations; using the production helper's Q2_ROWS vector length fixed that preparation error. No runtime source was changed.

## Machine-code gate

Compilation88123 completed0. Candidate BIG/SMALL reports170/108 VGPR versus169/107 baseline; LDS remains36864/27648 bytes, private/scratch/spills remain zero. Candidate removes the two scale-byte loads and their immediate packing at each repeated row. The four pre-matrix `vmcnt(2)` assembly waits disappear; canonical scale-word loads are issued before current WMMA, while extraction occurs in the later decoder. This is emitted-instruction evidence, not a claim that a particular aggregate ATT stall total was removed from wall time. Initial priming/final drain waits remain.

The CPU proof covers36 slices ×8 lanes ×4 independent byte positions ×256 byte values, proving exact selection and field bounds. Full GPU validation is stronger than that byte proof:113,246,208 hidden BF16 words,251,658,240 routed F32 words and41,943,040 final F32 words match bitwise across BIG and SMALL routes. Existing packet oracle also passes but exercises its original decode helpers; the new path is covered by the full routed equality.

## Timing and decision

GDB71741 exited normally0 under the shared GPU lock. Four alternating warm windows give:

|Scope|Baseline median ms|Candidate median ms|Ratio|
|---|---:|---:|---:|
|Down BIG+SMALL|82.005|80.554|1.018×|
|Complete routed FFN|238.269|232.594|1.024×|

Timing ranges overlap substantially (down baseline78.278–92.563ms, candidate70.798–81.545ms). One down window regresses. No confidence interval or sustained clock-normalized benefit is established. This does **not** support a large end-to-end gain, despite successfully removing the intended early waits. At the current108.36s compact-down share, even a real1.018× gain would save only about1.9s of1164s wall.

**Not integrated.** This closes the claim that those particular scale-assembly waits alone explain the large gap. It does not rule out a different pipeline/decoder architecture, nor prove that overlap is generally ineffective. Further repetition of this small change is lower priority than the unexplained matched dense-fixture/server gap and larger architectural opportunities. No full model was loaded and no new server TPS is claimed.

Reproduce source and CPU proof with `python3 bench/prepare_q2_scale_packet.py --output ~/.cache/ds41-runs/q2-scale-packet`; add `--compile` for the serialized private build. Review resources before executing the fixture. Retained plan/log/summary provide the exact evidence from this run.
