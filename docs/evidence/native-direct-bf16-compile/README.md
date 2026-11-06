# Native direct BF16: compile-only gate

**No GPU execution; no integration or follow-up variant.** The exact formula is CPU-qualified in [the source gate](../native-direct-bf16-source-gate/README.md). Current-command private MMB compilation completed normally in 46.675 s (original handle 27753). Offline extraction/audit handle 89035 also completed normally. Shared GPU lock was held for compilation; timeout was 300 s. No production files were modified.

Artifact: `~/.cache/ds41-runs/native-direct-bf16-compile-v1`. Reproduce source preparation with `bench/prepare_native_direct_bf16.py`, offline object inspection with `bench/audit_native_direct_bf16.py`. The frozen plan retains the complete original compile argv/cwd and source hashes. No math flags were added or removed. Current main raw native prefetch, geometry and precision are retained. The original exceptional packet body is verbatim after the fast-path branch; guarded direct packet decoding calls that helper without changing its shape/alignment guard or scalar fallback. This refactor does affect native SMALL/down code generation and is explicitly measured below. There are no new owners, arguments or exported ABI changes.

| Native function | Baseline VGPR | Candidate VGPR | LDS bytes | Private/spills |
|---|---:|---:|---:|---:|
| GU BIG | 190 | 190 | 36,864 | 0 |
| GU SMALL | 102 | 102 | 27,648 | 0 |
| Down BIG | 115 | 120 | 27,648 | 0 |
| Down SMALL | 85 | 90 | 18,432 | 0 |

These are code-object metadata, not achieved occupancy. No module occupancy API query was necessary to reject the instruction-population gate, and no occupancy improvement is claimed.

## Instruction result

The normal exponent path really removes dependent level-table loads, eight F32 multiplies and eight RNE add3 operations per eight-value packet. The exceptional fallback still contains those operations, correctly; whole-function opcode totals would conceal the normal-path result.

However, the emitted integer exponent/magnitude/zero/sign construction is expensive. `packet-region-counts.json` identifies exact instruction addresses for a representative first packet in native Down BIG. The candidate's normal-only region has **132 decoded entries / 112 VALU**, versus **131 entries / 85 VALU** in the baseline canonical region. The baseline lexical region includes sign alternatives while candidate excludes all exceptional fallback, deliberately favoring the candidate. These are bounded emitted-region counts, not execution frequencies or cycle predictions. Dual VALU is one decoded entry. Eight baseline F32 multiply and eight rounding add3 operations become zero; nine static baseline table-load entries become zero. The result removes memory dependencies but does not establish the requested 25% decoder instruction-population reduction. Added mask/control flow and integer work must not be called free.

The fixed candidate therefore **does not pass the compile-only material-improvement gate**. This is not evidence that exponent folding is mathematically invalid or that wait removal cannot help; no timing was performed. No formula/geometry/register-clamp sweep follows.

## Other-function identity

The frozen baseline is the current selector module c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420. Both modules contain 259 functions; 247 bodies are byte-identical. Four native bodies change. Eight non-native WTYPE61 bodies retain identical lengths but have raw byte differences. Independent strict relocation inspection in `non-native-relocations.json` proves these are only s_getpc/add/addc immediate adjustments resolving to the SAME object name, byte offset and full object SHA; all other instructions are identical. Thus all 255 non-native bodies are either raw-identical (247) or proven identical apart from constant relocation (8). The complete original and candidate disassemblies, metadata, per-packet excerpts and modules remain in the artifact directory.
