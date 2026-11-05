# Raw-packet consumer: host-only ATT source preparation

`bench/prepare_raw_packets_att.py` derives the diagnostic from raw sourceSHA676252f98b9d1fc2e3ab03c6a5026659ee43ae7b136677a680a6563eae207abb. It replaces ONLY the final host include with the byte-identical qualified expert29 ATT host (SHA df19f1dc...). The device-source prefix is asserted identical. No build/tool/GPU invocation occurs.

Prepared artifact directory: `~/.cache/ds41-runs/actual-iq2-raw-packets-att`. It contains explicit compile/link/trace argument arrays and source hashes. Compile/link retain frozen AoSoA library paths. The existing host arm name `DS41_IQ2_ATT_ARM=aosoa` selects the RAW-PACKET nibble consumer in this binary; `original` selects original IQ2. `DS41_IQ2_ATT_EXPERT=29`. This naming preserves the qualified host without changing kernel instantiations. All original CPU/inverse/full-output oracles execute before the hook. Expected selected nibble ordinal3, original BIG ordinal4; traceCSV must verify actual dispatch (historically189). Full427descriptor grid,22real descriptors,396real CTAs, Q2778 remain unchanged.

Before GPU profiling, extract candidate gfx1151 codeobject and compare its COMPLETE device `.text` bytes to raw-packets-source/gfx1151.hsaco; compare resources too (nibbleGU256VGPR/38SGPR/55,296LDS/0private/0spills/0scratch). Host-only source substitution is not proof of compiler identity. Abort if either gate fails. Reuse working private ATT provider/unversioned AQL library setup from qualified run; inherited provider environment must be preserved. No new profiler settings or kernel are proposed. Profiling needs root-coordinated exclusive flock; this commit authorizes no execution itself.

## Parent compile3379 identity gate

PASS: complete `.text` bytes match the numerically qualified raw candidate codeobject, and **all kernel AMD metadata records** match byte-for-byte. NibbleGU remains256VGPR/38SGPR/55,296B LDS/0private/0spills. `ldd` finds every library, including frozen AoSoA ggmlHIP/base via the planned RPATH. Hashes and exact resolution are recorded in `device-identity-gate.json`. GNUobjcopy does not support this AMD ELF target; ROCmllvm-objcopy performs the `.text` extraction. No GPU execution was part of this gate.

## Actual raw-packet ATT56507: complete-wave comparison

`bench/analyze_raw_packet_att.py` checks captured complete `.text`/`.note` against frozen codeobjects, dispatch189/matching ordinal3 (original ordinal4), all observed waves stitched throughendpgm with events inside wave intervals, and CSV/wave instruction+WMMA count agreement. Raw capture12,471,136B is below64MiB. No detected observed-wave integrity problem. Observed population: original40full+76sentinel; AoSoA38full+2half+68sentinel; raw38full+2half+1184sentinel. **Only full5120-WMMA waves** enter the following comparison, eliminating tail-work normalization. Unequal scheduling/locality/sentinel populations remain; this is one CU/SIMD sample, not a dispatch-wide timing decomposition.

| Decoder stall units / observed full-wave WMMA | Original IQ2 | AoSoA | Raw tuples |
|---|---:|---:|---:|
|VMEM-bearing waits|15.988|26.277|1.971|
|LDS-only waits|14.536|14.435|16.963|
|WMMA sites|22.133|21.883|22.547|
|Other VALU sites|28.012|23.519|24.666|

The four AoSoA pre-matrix packet-copy drains disappear. Raw deferred mixed wait0x9cad8 executes3040times on full waves, with38.51stall units/hit (0.602/observedWMMA): the former waits did not simply reappear at the final drain with equal sampled cost. Postmatrix barrier latency falls526.3→337.6units/hit; latency can include synchronization behavior and is not attributed solely to memory.

Largest remaining raw site is0x9c8ac `s_waitcnt lgkmcnt(3)` in LDS operand delivery (~57.2stall units/hit), followed by WMMA sites (~46–49/hit), loop operand-address updates and further LDS waits. This is the same operand-delivery/matrix region shared with original; it does not establish bank conflicts, WMMA hardware latency or utilization. Wait-site stall can reflect scheduler/resource dependencies, and VMEM-bearing instructions also wait on LDS. **These values are NOT GPUglobalidle or wall-time fractions and must not be summed/subtracted into a runtime budget.**

The measured compiler mechanism worked and sampled packet waits shrink substantially, but unprofiled wholeFFN has no gain (parent53543:GU140.369→136.093ms,whole226.225→228.768ms). No additional kernel change is justified from packet-wait removal alone. Remaining LDS/WMMA issues need stronger attribution than another packet/address variant; no such implementation is part of this receipt.

## Remaining operand-delivery mechanism (source/ISA audit only)

The repeated K16 backedge (0x9cad0→0x9c850) advances addresses and reloads four B fragments, followed by gate/up A fragments into reused v161:v176. The next K16 fragments are not staged concurrently with current K16 WMMA; each gate/up pair retains lgkmcnt dependencies. A true two-stage operand bank would add live registers beyond this256-VGPR envelope. Existing j-outer/two-B-bank control was slower (full0.979×, preloaded0.968×); register-held K16 control gave only about1.071× and removing fragment-tail guards about1.022×. Those controls do not exhaust a redesigned producer/consumer engine, but they rule out treating a generic fragment reorder as a demonstrated large gain. Warp-specialized producers would require new wave allocation, barriers and LDS ownership. No such rewrite is authorized by this sample alone; the full128K system attribution determines priority.
