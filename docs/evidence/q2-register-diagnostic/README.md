# Q2 packet register-storage diagnostic — not qualified

Profile-driven hypothesis: repeated private packet-array accesses cause avoidable traffic in the Q2 down loop. A private duplicate helper replaces q/dm/scales arrays with four-lane register vectors and assigns initialized scalar temporaries unconditionally after each validity branch. Source arithmetic and original GU geometry remain unchanged; no production edit.

Compile-only run98430 completed0. ISA/resource gate confirms BIG168→172VGPR and SMALL106→110; private40→0B and30→0 actual scratch instructions in each kernel. LDS unchanged, no reported spills. This proves removal of the targeted mechanism, not numerical correctness or speed.

First GDB run2277 exited1: CPU weight spot decode passes, complete hidden output matches, but full routed F32 comparison fails. No candidate timing or hardware-counter performance claim is valid. Performance profiling has been stopped pending mismatch characterization and CPU reference checks. The baseline may not be assumed wrong, nor may tolerance be relaxed without identifying the difference. Retained initial plan/resource/log receipts identify the failed binary/source. Main runtime remains unchanged; serving baseline401.849TPS.
