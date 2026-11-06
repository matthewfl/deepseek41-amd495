# HC norm rounding discriminator: unsupported

Offline source/ISA inspection only. No compilation, GPU execution, compiler-flag experiment or arithmetic source change.

The complete89,880-byte `norm.cu` fatbin extracted from the existing build object occurs byte-for-byte at file offset36,294,656 inside the **actual private DSO used by both HC fixture arms**. The receipt records hashes and descriptors; this is not an assumption that today's source matches an old library. The baseline symbol is `rms_norm_f32<1024,false,false,false>` at0xdd00, selected for ncols20480 by `rms_norm_f32_cuda`. Candidate is the guarded producer at0xcf00. Attached ISA excerpts preserve full symbols and PCs.

| Stage | Baseline actual ISA | Candidate actual ISA |
|---|---|---|
| Per-thread square sum |0xdde0 load,0xde0c `v_fmac_f32 v4,v6,v6`, loop stride1024 from+0 |0xdd90 initial square `v_mul_f32`,0xdda4..0xde2c nineteen serial square `v_fmac_f32` |
| Logical element order |tid+1024*k, k0..19 |h0..3, i0..4: tid+h*5120+i*1024, the same order |
| Warp reduction |XOR16/8/4/2/1, DS bpermute then F32 add |Same XOR order and add tree |
| Cross-warp reduction |one lane writes per warp, barrier,32 lane sums; same second XOR tree |Same helper/tree |
| Mean |0xdfd0..0xe038: div_scale×2, rcp, refinementFMA, div_fmas, div_fixup |0xdfb0..0xe018: matching full division sequence |
| Epsilon |0xe050 separate F32 add |0xe038 separate F32 add |
| rsqrt |subnormal check/scale, rsq0xe098, rescale/select |matching check/scale, rsq0xe0a8, rescale/select |
| Norm output |one F32 multiply by scale |one F32 multiply by scale |
| Descriptor FLOAT_MODE raw |0xf0 |0xf0 |

The initial candidate multiply versus baseline FMA(square,+0) is not a demonstrated source of the finite nonnegative square-sum discrepancy; both have the same raw floating-point mode. Crucially, the actual candidate does **not** lower the nineteen accumulation terms to separate VOPD multiply/add. VOPD arithmetic nearby belongs to collapse/output/address scheduling, not a different square-sum recurrence. There is no proof that inserting explicit fma would change this ISA, much less remove the measured difference.

The earlier backend result (R/collapse bitexact, tiny norm difference) still localizes the first observed numerical difference to the norm stage, but this audit does not establish its cause. Nor does it prove global equivalence from superficial opcode counts. The stager's downstream divergence remains an unresolved numerical gate, with selected IDs unchanged. No arithmetic patch or new build/GPU experiment is justified by this particular hypothesis. Keep HC unmerged/default-off; its conditional~8.6s full-run ceiling does not justify an open-ended chase.

Source ordering was separately audited in the actual-stager receipt: persistent attention block/split copy precedes pre-graph reset; set_prev sees attention coefficients, then combined FFNpre takes its own coefficients once, without an intervening consumer or cross-yield memo.
