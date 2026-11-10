# Dense phases for one calibrated UMC experiment: host preparation

Host compilation and ELF relocation passed; **no child/GPU execution**. These
four jobs can be appended to the parent-reviewed counter plan, not launched as
independent uncoordinated tests. Original host build2855 terminal0. Artifact:
`~/.cache/ds41-runs/dense-umc-phase-v2`; v1 is superseded before GPU execution.

The implementation reuses `check_ggml_qb_workspace.cpp` and its real bounded
native/mapped pool. Q_B is M32768/N2048/K1280; outputB M5120/N2048/K8192.
Both execute actual GGML MXFP8 decode, F32→BF16 input, BF16/F32acc/BF16 GEMM,
and BF16→F32 promotion. The second phase is isolated GemmEx on **the same three
actual converted pool spans**, not replacement reference allocations. No Lt
selection, new math library, precision change or matrix-layout experiment.

The copied current GGML HIP DSO hash is
`02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c`.
All four library identities and exact inherited current mmb compile definitions
are pinned in build-plan.json. The private context header and workspace-bank
header are byte-identical to main's build-source tree. In particular VISION,
NO_VMM and all other private-ABI macros are retained, NDEBUG removed and
assertions explicitly enabled. Runtime resolution is systemROCm7.2.4; this is
not the earlier7.14 library comparison. ELF -r checks have no unresolved symbols.
Actual inferior maps/pointer attributes still require the reviewed GPU run.

## Jobs and measured boundaries

Two binaries produce four children: query_b/output_b × native/mapped. Each has
a whole-GGML graph phase and an isolated-same-pool GEMM phase. Three warm calls
and an event-calibrated repeat count target1.1s before READY. Repeat count is
bounded1..4096. Each measured phase has event GPU milliseconds, repeat count,
child wall nanoseconds, shape, useful dot FLOPs/repeat and explicit backing/scope.
Logical byte fields remain null: this experiment must not manufacture physical
DDR traffic from useful operand bytes.

Standard output contains JSONL protocol only. Diagnostic printf output goes to
standard error. READY waits for exact type/phase GO; DONE waits for ACK; quality
readbacks happen only outside those windows. PASS is emitted after all physical
owners are freed and bank accounting reaches zero. The child asserts real and
effective UID1001. Root counter access is not inherited/used by the child.

Jobs use the agreed schema in jobs.json, with90s startup,15s per phase and30s exit
caps. Native/mapped flags are explicit0/1, avoiding inherited-environment
ambiguity. There is no GPU launch from the preparation script. The parent root
worker must validate the exact source/binary/DSO pins before accepting these jobs.
Keep their source worktree until the planned execution/pin check is complete.

## Preserved and added gates

The inherited gate compares every67,108,864 Q_B or10,485,760 outputB F32 output
against independently CPU-decoded BF16 operands and a separate GPU BF16 reference,
plus64 independently evaluated FP64 spots with the existing strict threshold.
First three pool spans must exactly match converted W/X/Y sizes. Both graph F32
and isolated BF16 outputs, original MXFP8/F32 inputs and converted BF16 W/X are
checked before measured phases and after each ACK. A new4KiB trailing physical
pool canary is initialized/read outside measurement. The total real pool remains
541,216,768B; usable capacity is reduced by4096B. Real mapped backing still
requires same GPU/CPU VA and successful mlock. Physical freeing precedes bank
refund. Separate numerical-reference owners remain explicitly outside the1GiB
experimental bank; this is not a full-serving admission proof.

These are deterministic synthetic nonconstant operands, not captured model
activations. Native/mapped ownership controls are not identical to the full
server's two-region allocator, all model owners or a long-context KV workload.
Actual pointer attributes and library maps are logged; successful mapped tests
would not by themselves establish that every serving buffer has the same
backing. New runtime behavior/oracles are pending execution; compilation alone
does not qualify the results.

Reproduce CPU preparation/build with
`bench/prepare_dense_umc_phase.py --output NEW_PRIVATE_DIRECTORY --build`.
This serial host build holds the shared lock but never executes either binary.
Do not run jobs before the parent approves the complete calibrated root plan.
