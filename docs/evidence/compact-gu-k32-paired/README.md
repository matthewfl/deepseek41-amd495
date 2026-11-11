# Paired K32 one-bank GU: residency discriminator

This fixed candidate targets the current expert gate/up stage's packet-delivery/frontier stalls. It halves the per-stage K extent while retaining fused gate/up computation, shared activation fragments, the original ascending K16 arithmetic and final DS4 activation/BF16 hidden edge. A single bank of three BF16[128,40] planes uses **30,720 bytes LDS**, versus the current 55,296 bytes. No global intermediate, second projection pass, producer role, cache owner or altered expert policy is introduced.

This is distinct from the old paired K32 **double-bank** kernel (61,440 bytes and severe spills), and from the tested **sequential** K32 GATE+UP pair (two input traversals plus a global F32 gate plane). Their negative results remain valid but do not measure this one-bank paired organization. The tradeoff is explicit: stage barriers/control double from 80 to 160 stages; extra residency might hide packet latency, but need not overcome those costs. This is one resource-driven layout, not a tile sweep.

## Current resource result

An append-only private translation unit compiled in 47.93 seconds without running a kernel. The candidate uses **247 VGPRs, 40 SGPRs, zero spills/private bytes and 30,720 bytes LDS**. The current cached-selector baseline uses 253 VGPRs and 55,296 bytes LDS. A bounded GDB module query returns **two versus one** predicted active 256-thread blocks. This is an API resource advantage, not measured achieved residency or a performance gain. No root change, power change or model load was needed.

CPU geometry checks establish unique A/U/B packet writers, 16-byte alignment, safe epilogue scratch, correct eight-slice K256 addressing/scale refresh and unchanged ascending K16 order. The decoder reuses the already-qualified K32 selector arithmetic. GPU outputs remain unqualified at this checkpoint.

## Numerical and performance gates fixed before execution

First run q128 and q341 numerical-only controls. Retain all inherited full F32/BF16 bit-exact comparisons to current cached-selector, canonical and independently CPU-decoded BF16 operands; all 188,743,680 decoded weight words; 32 FP64 spots; finite/poison checks; input/pointer/format immutability. The module-only host additionally guards every allocation with 256-byte canaries. No threshold is relaxed. Only if both cases pass may the identical binary run three-second warmups and two ABBA rounds of >=one-second event windows.

Require **at least 1.25× complete paired-GU gain at both sizes**, with both round directions positive, before considering a complete mixed-FFN test. Timing includes all candidate stages/activation/output work. No whole-server benchmark or integration follows from resource metadata alone.

The current traced compact BIG GU budget is about 154.7 seconds out of 1,043.5 seconds. Even a transferable 1.5× improvement there would save only about 51.6 seconds, not the entire 1000-TPS gap; eligibility/coverage and the unchanged remainder still matter. The broader target remains active and requires coupled gains.

Reproduce the device compile with `python3 bench/prepare_compact_k32_paired.py --compile --output NEW_DIRECTORY`. The present host preparation/runner deliberately pin this frozen device artifact and the exact current c382 baseline; commands and pins are recorded in their plans. The small host compile uses current headers after fixing obsolete historical include paths; no GPU work occurred during that preparation.
