# Independent dedicated-K32 IQ2 CPU decode/mapping proof

`OPENBLAS_NUM_THREADS=1 python3 bench/check_compact_k32_decode.py` passes using frozen pure-CPU libggml-base SHA a4b3036b… exports `dequantize_row_iq2_xxs` and `ggml_fp32_to_bf16_row_ref` as the independent canonical C oracle. No HIP/backend initialization, build, or GPU. NumPy candidate models existing production selector constants, three-magnitude BF16 RNE and sign XOR; it does not call the oracle to construct candidate values.

- All256grid×128sign×16subscale combinations at EACH of4lanes,20 finite F16 scales including±zero/subnormal/extrema:335,544,320 BF16 words identical.
- Full128rows×K5120,160K32 stages, row/block-dependent scales:655,360 words identical. Dedicated mapping `row=tid/4+i*64`, `il=tid&3`, group=`ks&7`, block=`ks/8`, offset=`8*il` covers each128×32 tile once. Odd origins32/96/160/224 are included; scale-cache association refreshes every8 stages.
-64 row/token tail combinations: no padding overwrite, invalid rows/tokens zeroed without a modeled source dereference. All8 padding elements per40-element row remain poisoned. Source LDS20480B; epilogue8×256F32=8192B fits B10240B. Register allocation/actual occupancy NOT measured.
- Existing independent finite arithmetic theorem additionally passes all6,094,848 finite-F16/subscale/signed-magnitude cases. NaN/Inf weight scales excluded consistently with current supported contract.

Read-only review of `/home/llm-server/ds41-compact-k32-sequential/bench/compact_gu_k32_sequential.cuh` found no mapping/barrier/epilogue blocker after null-weight guard addition. `ks/8`, `qs+4*(ks&7)` and scale refresh every8 are consistent. Next-scale prefetch only updates registers after current A was decoded into LDS; current WMMA does not consume those scalar registers. Each epilogue conditional arm reaches two workgroup barriers; scratch ownership is wave-disjoint. The module caller must retain GATE's F32 plane until UP finishes and supply GATE store_f32=true / UP correct BF16 output contract.

This proves CPU arithmetic/indexing only. It does not certify compiler half/vector lowering, real LDS operations/barriers, GPU F32 gate/up outputs, spills/residency, or any speedup. Existing splitK64 negative remains a separate full-operation comparator; no removal of its charging requirements follows from this proof.
