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

## Repair and controlled followup

Experimental source repair is preserved separately on `perf/ffn17`, commit
`ce5bb3d`. It replaces `wb[2]` with named Blocks,
processes each row through a compile-time helper, and declares the actual128
thread launch bound. Before any GPU run the same resource audit confirmed:

| Candidate kernel | VGPR | SGPR | LDS | Private | Spills | Max workgroup |
|---|---:|---:|---:|---:|---:|---:|
| Repaired gate/up | 191 | 34 | 0 | 0 | 0/0 | 128 |
| Repaired down | 110 | 25 | 0 | 0 | 0/0 | 128 |

Only after this check did the same eight-case full-pipeline/oracle screen run.
It completed exit0 with an empty error log. Normal q3 native candidate fell
from the original12.783ms to3.877ms, confirming a major implementation defect.
However it still lost against its interleaved baseline2.059ms (0.531x).
Normal q3 one-native/18-route mixed measured1.082ms baseline versus1.209ms
candidate (0.895x). At q2 all-native the result was1.359ms versus2.527ms;
one-native/12 routes was0.768ms versus0.925ms. Scale-extreme q3 native was
2.005ms versus5.365ms.

All GPU encoding checks passed again. Finite normal baseline/candidate NMSE
remained<=4.28705e-11; candidate/F64 oracle NMSE<=1.66617e-10; nonfinite
category mismatches remained zero. Extreme matrices include a NaN scale in
every native row, so their zero finite NMSE does not qualify isolated finite
scale extremes. No teacher or end-to-end quality claim is made.

The repaired implementation is unsuitable for integration. The fair conclusion
is narrower than rejecting the underlying instruction or algorithm: its191
VGPR gate/up, FP8 conversion/control-flow work and changed accumulation
scheduling still outweigh the packed-dot benefit. No runtime counters were
collected to assign exact fractions to those costs. No further GPU tuning was
performed after this justified repair.

Raw repaired output and resource summary:
[expert-native-dot2-repaired-2026-10-23.csv](evidence/expert-native-dot2-repaired-2026-10-23.csv),
[expert-native-dot2-repaired-resources-2026-10-23.json](evidence/expert-native-dot2-repaired-resources-2026-10-23.json).

## Final bounded producer-predecode variant

Experimental source commit `650fd7b` moves normalized FP8-to-F16 conversion
out of every projection row into the existing activation quantization producer.
The producer retains restored BF16 for exceptional scalar fallback and the
per32 E8M0 scale. Each projection now loads normalized half2 directly. This
removes a specific repeated conversion cost without expanding any weights.
At q3 the extra normalized arrays total184320 input bytes plus82944 hidden
bytes=267264bytes; replacing prior raw codes increases scratch by133632bytes.
Both producer cost and scratch use are included in the whole-pipeline screen.

Resource inspection again preceded GPU execution. Candidate gate/up now uses
62VGPR/32SGPR and down40VGPR/25SGPR; both have0LDS,0private memory,0VGPR/SGPR
spills and128-thread maximum workgroup. Thus both identified defects—hidden
LDS and per-row normalized activation decoding—were addressed before the last
comparison. The eight-case screen completed exit0 with empty error log.

| q | Formats | Interleaved baseline ms | Predecoded candidate ms | Speedup |
|---|---|---:|---:|---:|
| 2 | Native | 1.400894 | 1.604868 | 0.873x |
| 3 | Native | 2.046695 | 2.349442 | 0.871x |
| 2 | One native/12routes | 0.812467 | 0.839760 | 0.967x |
| 3 | One native/18routes | 1.156854 | 1.166147 | 0.992x |

The native candidate is much faster than its defective first implementation,
but still slower than its current interleaved baseline. The realistic mixed
q3 case supplies no gain. Nonfinite category mismatches remain zero; normal
baseline/candidate and F64 oracle errors are unchanged from the prior variant.
The NaN-containing scale-extreme cases retain the limitation described above
and are not finite-extreme quality qualification.

This closes the bounded implementation path after testing both concrete
repairs. There is no production integration or further parameter tuning.
The evidence does not prove every possible normalized-dot algorithm inferior;
it shows these progressively corrected full-pipeline implementations fail to
improve the relevant workload.

Raw final output and resources:
[expert-native-dot2-predecoded-2026-10-23.csv](evidence/expert-native-dot2-predecoded-2026-10-23.csv),
[expert-native-dot2-predecoded-resources-2026-10-23.json](evidence/expert-native-dot2-predecoded-resources-2026-10-23.json).
