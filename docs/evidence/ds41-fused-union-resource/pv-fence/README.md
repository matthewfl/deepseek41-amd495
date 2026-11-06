# One targeted PV scheduling correction

Compiler-only `sched_barrier(0)` after each unrolled PV WMMA prevents all eight value-fragment hoisting; no CTA barrier or math/order change. The compiled ISA now reuses one8word fragment v187:v194, with load→WMMA pairs at0x2c20..0x2ce4. This mechanism succeeded. Actual VGPR falls249→226, but the strong≤192 gate still fails. LDS57,632B/private0/spill0/actualscratch0. No GPU execution.

The peak now includes five QK K-fragments (v178:v209 andv218:v225,40words) and score accumulatorv210:v217 while persistent Qv1:v64 and outputv65:v128 remain live. Source budget assumed a scoped8word K fragment too; compiler QK preloading makes that assumption false. No next scheduling variant was applied automatically. Original fixed and PV-corrected artifacts remain separate.
