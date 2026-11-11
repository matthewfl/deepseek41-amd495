# Generated GU: reuse versus live-set compile controls

Compile-only follow-up to the equal eight-expert test, which measured production
2.455ms versus generated64×64 GU5.354ms. No GPU job, precision change, production
integration or new serving result occurred here.

The measured smaller tile repeats weight decoding at N128. Restoring128-query
reuse in the original direct expression spills heavily. These controls examine
specific live-set mechanisms rather than sweep parameters:

|Compile|Reason|Tile M×N|Private bytes/thread|VGPR spill count|
|---|---|---:|---:|---:|
|Sequential gate/up|Consume gate before decoding up|128×128|976|427|
|Packet decoder|Compute addresses/scale/grid/sign per8 weights, then broadcast elements|128×128|932|288|
|Packet decoder, smaller M|Keep128-query decode reuse; halve accumulators|64×128|244|60|

All three allocate256 VGPRs and fail the zero-private-memory gate. The first
two use the same full output reuse as production. The third repeats activation
delivery across twice as many channel tiles while retaining the128-query
weight reuse; its LDS allocation is16KiB. None was timed or numerically
qualified. The earlier spill-free64×64 result remains the only generated
grouped kernel with complete numerical/timing qualification.

The compiler's TTGIR preserves separate gate and up dots after their respective
decoders, so source-order reassociation alone does not solve the register
pressure. The packed decoder introduces a3D packet/element layout before
reshaping into matrix operands. Reduced spill counts are not evidence of a
runtime gain: layout conversions and residual private traffic still need
consideration. No claim is made that all spilling kernels must lose, but none
provides a credible substantial improvement over the already faster production
kernel sufficient to justify another timed run.

This closes these three direct-expression controls. Continuing with a compiler
approach would require explicit operand-layout/lifetime control and an
independently validated decoder, rather than another default tile/stage sweep.
The packet expression remains bench-only and unqualified; it is not a new codec
or supported runtime path. Production remains569.632 aggregate four128K TPS.

The adjacent receipts pin every compiled artifact and source version. Generator:
`bench/compile_triton_iq2_gu.py`, with `--grouped-sequential`, optionally
`--packed`, `--stages 1`, and the stated `--tile`/`--query-tile` values.
