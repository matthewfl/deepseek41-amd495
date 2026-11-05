# Corrected Q2 actual-roster ATT preparation (source only)

`bench/prepare_q2_register_att.py` asserts the frozen raw-packet source and qualified ATT host hashes, preserves the complete device prefix and all device declarations in the host, and replaces only the host diagnostic branch. It never builds or executes a compiler, profiler or GPU process. Generated artifacts: `~/.cache/ds41-runs/actual-q2-register-att` (compile/link/trace argument arrays, host/source and receipt).

All original representation/inverse/full hidden/final correctness checks run before the hook. The target reuses their hidden buffer, exact corrected `q2_register_down<128,64>` specialization/call and original down weights. Expert29 has2778 queries:427descriptor capacity,22valid descriptors,40Mtiles,880real/17080grid CTAs. Filtered invalid slots remain UINT32_MAX. SMALL does not apply to this expert. Two full BIG calls precede the hook (baseline and candidate correctness), then warm target ordinal3 and selected target ordinal4. The regex selects this exact specialization, excluding SMALL; actual kernel CSV must confirm ordinal and geometry rather than assuming a historical global dispatch ID.

Enable only `DS41_Q2_ATT=1`; retain the qualified private ATT/AQL provider environment. The hook returns before timing loops. Compile/link retain frozen AoSoA dependencies. Before ANY profiling, extract codeobject with ROCm LLVM tools: require complete device `.text` byte identity AND all kernel metadata identity against raw-packets-source/gfx1151.hsaco. Q2 BIG is169VGPR/36864B LDS/private0/scratch0. Abort on mismatch; source identity alone is insufficient. No build, identity gate or execution has been performed for this artifact.

The single selected trace should locate instruction latency/stalls at packet-load/scale-byte assembly waits before current WMMA, codec/BF16 conversion, operand LDS/barriers, WMMA dependencies and stores. It is a discriminator for residual84ms down cost after scratch removal, not a fix or throughput claim. Decoder wave aggregates are not additive wall-time fractions. No new geometry, arithmetic, activation precision, power or expert policy is introduced.

Reproduce preparation:

```
python3 bench/prepare_q2_register_att.py \
 --raw ~/.cache/ds41-runs/actual-iq2-bf16table-raw-packets-source \
 --qualified-att ~/.cache/ds41-runs/actual-iq2-raw-packets-att \
 --output ~/.cache/ds41-runs/actual-q2-register-att
```

## Offline compile53076 identity gate

PASS: full device `.text`4,968,304B SHA2568c4bc30d2c7e49a4f6b6e68616fba3fc7de317aec30611f69280881abbe0d98a matches frozen raw candidate, and all AMD kernel metadata records are byte-identical. Exact corrected Q2 BIG169VGPR/42SGPR/36,864B LDS/private0/spills0. `ldd` resolves every dependency, including frozen AoSoA ggml HIP/base. Receipt records binary/object/codeobject hashes and resolution. ROCm LLVM extraction only; no GPU execution.
