# Generic CPY closure: one 40 MiB control

Decision: defer production integration. This is a positive isolated copy-service control, not a current serving speedup claim. No further sizes, stager tests, or runtime changes are proposed.

The actual GGML graph copies fresh contiguous F32[5120,2048] with CONT (41,943,040 bytes). Native and legitimate normal CUDA host-spill mapped owners were tested separately. The native arm uses the mandatory provider; the mapped arm uses an explicit same-bank reservation and the normal spill allocator. Pointer-owner receipts and full physical refunds are retained in the logs. This does not prove production copy backing.

Build 21554 and GDB run 30166 both exited 0. Four processes per backing ran baseline/candidate/candidate/baseline, each with three windows of three synchronized graph executions after warmup. Native pooled median: 0.379715 → 0.358815 ms (1.058×). Mapped: 1.528802 → 0.560135 ms (2.729×). Raw windows are in summary.json and all eight logs. These are component results; no thermal or physical-DDR causal claim is made.

Full typed raw-copy, source immutability, canary, conversion, fallback, graph capture and three replay checks passed, with all booked physical charges refunded. The separate 1 MiB control was negative (bdb84a3f); it remains part of the evidence and rules out the earlier universal 1 MiB CPY proposal.

## Current source eligibility

The former 40 MiB HC collapse CONT was eligible: fresh DS4_HC mode-6 F32[5120,2048] output is contiguous. Parent removed that redundant CONT in 2133b45a after paired state equality. The former 512 MiB indexer-score CONT was likewise removed by the independently qualified score-copy change. Neither can support a remaining CPY benefit claim.

Remaining inspected source boundaries do not establish another current ≥40 MiB eligible copy:

- MLA output-A/lowrank CONT consumes a permuted, noncontiguous source; the contiguous raw-byte branch cannot handle it.
- KV transpose CONT also consumes a noncontiguous source.
- Official indexer query [128,32,2048] F32 is 32 MiB, below this tested threshold.
- Raw-window, compressor-state and selected-ID copies are smaller (selected I32[512,2048] is 4 MiB).
- Packed shared FFN only materializes when its input is noncontiguous; the normal qualified path is already contiguous. No profiled large execution of that fallback was established.
- Large boundary backend_tensor_copy / tensor_set / tensor_get calls are outside ggml_cuda_cpy and unaffected.
- Legacy, gathered, MTP and unusual-tail possibilities are not evidence of a current qualified-profile target.

This is a scoped audit of the qualified current stager path, not a claim that every possible library graph lacks large CPY operations.

## Reproducibility and disposition

compile.sh, run-floor.sh, compile.log and raw GDB logs are preserved. sha256.json pins the candidate DSO, executables and exact source at test time. private-shared-candidate.patch plus copy-bytes.cuh.snapshot preserve the unmerged shared CONCAT/CPY candidate. The patch is evidence only: runtime CONCAT and CPY files were restored locally, leaving clean validated CONCAT unchanged. Parent owns removal of the old default-off CPY control from main (976b84cd). No generic CPY source should be imported from this receipt.

All owned jobs are terminal and GPU locks released. No full-model run was performed for this control.
