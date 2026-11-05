# Qualified Q2 packet register-storage control

One profile-driven mechanism: the original Q2 prefetch lambda leaves six q/dm dwords per workitem in private scratch for each K64 step. This control stores packet fields in register vectors and materializes a scalar before bit-casting dm. Direct bit-cast of a vector component produced incorrect scale reuse in an earlier candidate; that failure is retained separately, not hidden by tolerances. All GU, activation precision, weights, row order and matrix geometry remain unchanged. No production TPS claim.

Corrected compile65159 completed0. GDB28006 exited normally. Exact CPU packet-decode checks cover294,912 BF16 words for128 valid rows and another294,912 words with97 valid rows and zero tails, across all36 K64 slices of an actual expert. Full113,246,208 hidden BF16 words,251,658,240 routed F32 words and41,943,040 final F32 words agree bitwise. CPU independent spot weight decoding also passes. Snapshot/weights provenance remains actual captured input/routes plus baseline prepared-GGUF weights, not authenticated captured payloads. Diagnostic GPU owners5,887,135,496B include unchanged unused wide-GU staging; it is not a production admission proof.

|Resource|Original BIG / SMALL|Corrected BIG / SMALL|
|---|---:|---:|
|VGPR metadata|168 /106|169 /107|
|LDS bytes|36,864 /27,648|36,864 /27,648|
|Private bytes|40 /40|0 /0|
|Actual scratch instructions|30 /30|0 /0|

Both corrected kernels restore16 independent F16→F32 conversions (initial and repeating stages) versus the broken vector candidate's4. No reported register spills. SDK CSV VGPR fields differ from code-object/API metadata; resource comparisons above use the latter, not an assumed physical occupancy from CSV counts.

Four alternating warm timing windows give median down89.4927→84.2759ms (1.0619×), complete routed FFN243.9804→237.9048ms (1.0255×). One whole-candidate window regresses; intervals overlap. These are operator measurements on one actual layer/band, not four-stream128K HTTP results. No further tile/packet tuning follows this modest result.

One bounded two-event GCEA pass55308 completed0 with all correctness checks retained. Original BIG+SMALL requested reads16.844145824GB and writes3.819406848GB; corrected reads10.084574560GB and writes1.006318848GB. Logical routed output is1.006632960GB. Selected dispatch21/22 versus29/30, same binary/inputs/weights/geometry; profiled combined durations102.903867 versus93.610163ms are separate from warm timing medians. The read/write reduction supports attribution of the excess traffic to private packet accesses. It is not a direct1:1 mapping of source scratch accesses to physical DDR bytes; caches/writeback/controller request semantics remain relevant.

Large traffic reduction with only modest wall improvement demonstrates that this traffic was not the dominant removable wall cost. The change is suitable as a small exact correction to packet storage, not a basis to predict1000TPS. No full model startup was needed. Next work must target larger compute/dependency costs; the hot BF16 expansion assessment is separately deferred on limited plausible upside.

Production storage patch is committed as `d39802f`, confined to `mmb.cu` (16 insertions/6 deletions). The real production TU independently compiles Q2 BIG/SMALL, F32/F16-output specializations with private0, scratch0 and independent scale conversions. Main build18685 completed0: `ninja -C build/server -j32 ds41-server`, shared lock held; linked server successfully. The paired operator correctness results above cover F32 routed output; F16-output specializations have compile/ISA evidence only. No full-model run or updated HTTP throughput is claimed.
