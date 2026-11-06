# Analogous QK fragment scheduling correction

One compiler-only sched_barrier(0) after each unrolled QK WMMA, preserving the previously qualified PV scheduling fence and every arithmetic order/geometry. Compile completed normally in about0.9s, then released the shared lock to the FFN agent. No GPU execution.

Actual ISA now reuses one8word K fragment v178:v185 across all eight QK WMMAs0x246c..0x2530, with score accumulatorv186:v193. PV similarly retains one value fragmentv187:v194 at0x2c24..0x2ce8. Thus both scoped-fragment mechanisms worked; actual registers226→195. LDS57,632B,28SGPR,private/spill0 and actual scratch0.

The strong≤192 allocation premise still fails (195logical alreadyexceeds it). No register clamp or metadata modification, and no automatic fourth variant. Qv1:v64 and Ov65:v128 remain persistent through the loop; roughly49 additional words v129:v177 contain control, upcoming packet/membership, addresses/indices before the scoped current fragments. Exact compiler allocation—not the earlier rough source estimate—determines this remaining peak. Root must review any further change before execution.
