# Native FP4 normalized dot2: compiled-resource audit

The initial normalized F16-dot2 implementation is preserved on branch
`perf/ffn17`, commit `ec56894`, in worktree
`/home/llm-server/.cache/ds41-worktrees/ffn17`. Its standalone diagnostic is
`tests/runtime/screen_native_fp4_dot2.cu`, with helper
`native_fp4_dot2_prototype.cuh`; these are experimental sources, not an engine
change. Initial raw evidence is in that branch's commit `7fd475a` and artifact
`~/.cache/ds41-runs/ffn17/native-f16dot2.csv`.

Initial q3 full pipeline regressed from1.953ms to12.783ms all-native and from
1.030ms to1.910ms with one native/18routes. The implementation is unsuitable,
but this result does **not** reject the normalized-dot2 algorithm: inspecting
the already-built code object found an avoidable resource defect.

| Kernel | VGPR | SGPR | LDS bytes/CTA | Private bytes | VGPR/SGPR spills |
|---|---:|---:|---:|---:|---:|
| Baseline gate/up | 58 | 34 | 0 | 0 | 0/0 |
| Candidate gate/up | 80 | 41 | 49152 | 0 | 0/0 |
| Baseline down | 149 | 78 | 0 | 0 | 0/0 |
| Candidate down | 110 | 28 | 49152 | 0 | 0/0 |

The candidate's dynamically indexed `Block<4> wb[2]` occupies48bytes per
thread and is lowered to LDS. Metadata allows1024threads, accounting for the
48*1024=49152-byte allocation despite actual128-thread launches. ISA includes
`v_mul_lo_u32 ...,48`, LDS stores for the two24-byte Blocks, and indexed LDS
loads. This can severely restrict CTA occupancy; actual runtime occupancy was
not queried during the audit. No scratch instructions or compiler-reported
register spills occur.

The intended instructions are present: candidate gate/up has32 static
`v_dot2_f32_f16` and32 `v_perm_b32`; down has16 of each. The row loop executes
these bodies twice. Full static instruction counts are2771/1897 versus
baseline1647/788; branch counts79/75 versus6/6. These counts include both fast
and scalar fallback paths and FP8 conversion branches, so they are not dynamic
instruction counts. The two-row loop also repeats activation decoding instead
of exposing baseline's four independent accumulation streams.

A fair followup first removes dynamic Block indexing using named Blocks and
compile-time row processing and bounds the actual128-thread launch. Inspect
LDS/spills before timing. Only then repeat the same whole-pipeline/oracle
screen. The current evidence rejects one implementation and identifies a
specific repair; it does not establish that repair will be faster.

Reproduce the CPU-only audit of the original artifact:

```sh
python3 tools/diagnostics/audit_native_dot2_binary.py \
  ~/.cache/ds41-runs/ffn17/screen-native-fp4-dot2 \
  --output /tmp/native-dot2-resources.json
```

The script extracts the existing gfx1151 object with LLVM tools, records binary
and object SHA256, and reports resources/static instructions. It performs no
compilation or GPU work. Checked-in summary:
[expert-native-dot2-resource-audit-2026-10-23.json](evidence/expert-native-dot2-resource-audit-2026-10-23.json).
