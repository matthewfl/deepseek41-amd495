# Fixed packed native BF16 decoder: complete-operation qualification

The source-only estimate in [the earlier gate](../native-packed-bf16-source-gate/README.md) was not a compiler result or lower bound. **Before any GPU results, the parent explicitly amended the gate** to allow this one fixed implementation and proper numerical/whole-operation testing, rather than rejecting it on an estimated 25% instruction reduction. No formula or geometry sweep was authorized or performed.

Artifact: `~/.cache/ds41-runs/native-packed-bf16-compile-v1`, qualification subdirectory. Source preparation is `bench/prepare_native_packed_bf16.py`; offline resource/body audit is `bench/audit_native_packed_bf16.py`. Private current-command compile handle 19456 exited 0 in 45.725 s; offline audit 38539 exited 0. Private original-manifest relink and three host binaries plus the tiny decode oracle compiled under handle 71894, exit 0. The fixed GDB suite original handle is 51584. No production source/default changed.

The normal exponent 2..252 arm forms four packed BF16 table words once per exponent, performs two byte permutes per pair, selects each half by magnitude bit 2, and XORs code sign bits. Exponents 0,1,253,254,255 retain verbatim canonical F32 arithmetic/software BF16 rounding. Source proof covers every byte/exponent pair. Native raw prefetch, precision, K order, input policy, routing, geometry and all output epilogues remain unchanged.

## Runtime/source provenance

Baseline HIP DSO is d42af260b1ecea6d3c99787dcbe033967b2a4bd728daffbe7fb65cfe4bd0bef3 from the finalized current profile's immutable runtime snapshot. Its MMB codeobject is c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420. Candidate relink uses the original selector-production manifest, verifies all 233 non-MMB link objects, and replaces only MMB. All three common CPU/base/GGML DSOs are copied from that same current snapshot. Executables, source/driver, DSOs and intended production environment are hashed in the frozen plan. `ldd` receipts resolve both arms to their explicit private bank plus native ROCm.

Both modules have 259 functions. All 255 non-native bodies are unchanged: 247 raw-identical, eight independently proven constant-address relocations to the same object name/offset/full-content SHA. The four intended native bodies change. Codeobject resources:

| Function | Baseline → candidate VGPR | LDS bytes | Private/spills |
|---|---:|---:|---:|
| Native GU BIG | 190 → 190 | 36,864 | 0 |
| Native GU SMALL | 102 → 102 | 27,648 | 0 |
| Native down BIG | 115 → 119 | 27,648 | 0 |
| Native down SMALL | 85 → 89 | 18,432 | 0 |

These metadata do not measure achieved residency. No occupancy or global-idle inference is made. Normal-arm weight consumer removes dependent F32 level-table loads, F32 multiplication and software RNE; exceptional fallback correctly retains them. The integer tables/selectors/masks/signs have real cost, measured only as part of the complete operation below.

## Numerical and measurement scope

The maintained four-member GGML FFN fixture retains all 384 expert owner allocations, 48 original authentic six-address native payloads and synthetic compact payloads. Inputs and routes are synthetic. No official/live model activation or adaptive version roster is claimed. Additional host-only routing controls concentrate routes on those same 48 native experts; no payload alias/repack or extra native representation is introduced.

Two representative native-heavy uniform cases are T256/member (packed 1,024 rows, exactly 128 routes per native expert) and T682/member (packed 2,728 rows, exactly 341 routes per expert). The latter has an 85-row final BN128 tail. Split-member q32 and q85..86 exercise SMALL/tail handling; packed cases exercise BIG. A third T2048/member fixture retains the original three mixed rosters at 8,192 packed rows. Additional native-heavy skew cases are reported but do not replace the representative gate.

Predeclared integration gate: at least **1.20× complete packed FFN** at both uniform q128 and q341, with both paired rounds meeting that direction/threshold. Two A/B/B/A rounds are run per shape, with all three roster scenarios retained per process. Events enclose the complete unchanged GGML operation: input conversion/gather, GU, hidden native conversion, down, scatter/combine and shared-input addition; no isolated-GU or decoder-only timing substitutes for it. All original capture/replay and split/packed checks remain. The host events occur before the external cross-library dump/FP64 observers, so any subsequent correctness failure invalidates timings and stops the suite.

The separate tiny GPU oracle compiles exact extracted baseline/candidate helper source, compares all 524,288 BF16 output words across every pair byte and exponent, and checks independent CPU canonical multiplication/RNE for every non-NaN case. NaNs require exact candidate/baseline GPU identity, rather than assuming CPU payload rules. Full BF16 hidden and full F32 final output hashes are compared across every process in both banks; split/packed/replay identity and all referenced-weight checksums remain strict. Independent 64-channel FP64 native GU hidden spots are checked for the first baseline/candidate of each size. Input token 0, route 0, expert 0 and routing factor 1/21 are unchanged by the host routing controls. No tolerance is changed.

All inherited profiler/audit/preload and GGML/LUCE/DS41 variables are scrubbed before reinstalling the frozen current production flag set and explicit fixture variables. The enclosing shared GPU lock is retained across all children; descendant PIDs and PGIDs are killed/reaped and checked on failure/timeout. No model load or power-policy change is involved.

Final timing/correctness outcome is in `timing-summary.json`; no serving TPS forecast or physical DDR bandwidth claim follows from this model-free control.

## Outcome

All 24 complete-FFN GDB processes and the exhaustive decode GDB exited normally; all source/module/executable/DSO pins remained unchanged. The parent requested graceful early stopping after the failed native-heavy gates. The existing STOP hook was set, but the final child had already started; it completed normally, so the full original suite finished without restart. No extra capture or variant followed.

| Complete packed FFN case | Baseline ms | Candidate ms | Speedup | Paired-round speedups |
|---|---:|---:|---:|---|
| Native-heavy uniform q128 | 30.7072 | 29.2255 | 1.05070× | 1.05712×, 1.04441× |
| Native-heavy uniform q341 | 81.9220 | 76.0991 | 1.07652× | 1.07899×, 1.07400× |
| Original mixed uniform, N8192 | 204.1943 | 202.3888 | 1.00892× | 0.99007×, 1.02774× |
| Original mixed hot, N8192 | 267.8183 | 262.7866 | 1.01915× | 1.04824×, 0.99094× |
| Original mixed disjoint, N8192 | 217.0785 | 217.5137 | 0.99800× | 0.97109×, 1.02584× |

The **predeclared 1.20× native-heavy complete-operation gate fails at both representative sizes**. Mixed-roster results are small and directionally noisy. The fixed candidate is closed for integration; no further formula, geometry or compiler refinement is proposed. These are correct model-free operation measurements, not a claim of universal impossibility for direct BF16 construction.

The actual representative normal DOWN packet region has 92 emitted entries / 81 VALU, including its range guard; eight permutes, zero F32 multiply, zero RNE add3 and zero level-table VMEM loads. Exact PC ranges are in `normal-packet-opcodes.json`. These static, favorable normal-arm counts are not a complete dynamic decoder count or walltime model. They demonstrate why the earlier 94-operation source estimate could not substitute for compilation/testing. They do not explain the measured speed ratios causally.
