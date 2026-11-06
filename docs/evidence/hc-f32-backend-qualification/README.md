# Backend F32 HC qualification: first identity observer failure

Frozen v1: `~/.cache/ds41-runs/hc-f32-backend-qualification-v1`; original handle34369, GDB inferior604140 exited1 via caught host exception. All source/weight/runtime/artifact pins agree before/after. Shared lock is released.

All three amplitude cases1/1e-6/1e8 passed unchanged full mix/Sinkhorn split/previous-pre collapse comparisons and128 FP64 plus OFF normalized CPU spots before capture. Normal mix NMSE6.5416e-12, small7.18397e-12 OFF/5.54154e-14 ON FP64, large8.09627e-12 OFF/4.73079e-14 ON FP64. No timing or full refund gate was reached.

The first OFF graph capture exposes the RMS kernel name, but HIP `hipKernelNameRefByPtr` returns null for a BLAS kernel node. The fixture explicitly throws `kernel identity available`; this receipt does not claim fusion dispatch verification, successful capture qualification, or performance. The frozen failure is preserved without a retry.

Read-only inspection shows the candidate exports registered host-function pointers `ds4_hc_f32_partial/finish` and their `__device_stub__` functions. A proposed host-only repair would qualify those pointers/names first and compare captured function identity directly, while explicitly logging unrelated unnamed BLAS nodes. This requires root review before any subsequent run.

## Qualified v3 registered-address observer

V2 additionally established that dereferencing the exported Dsymbol obtains the stub address, which is not HIP's registration key. Exact saved compiler assembly passes the Dsymbol address directly to both launch and `__hipRegisterFunction`. V3 uses that address, logs the distinct stub, and requires exact `hipKernelNameRefByPtr` names before capture. No runtime/device/threshold changed. Both earlier failures remain preserved.

Frozen v3: `~/.cache/ds41-runs/hc-f32-backend-qualification-v3`. Original hostbuild17757 compiled/linked in1.266/.032s, terminal0. Authorized run97139/GDB inferior604500 exited normally,3.187s processwall, source/runtime/actualweights/artifact pins equal before/after. Candidate DSO SHA256 `9d811cd8301212ae9b3ddf8664b4d897349d30506c57e41bfac7ffafb20a508a` is unchanged.

Actual captured ON graph contains exactly one qualified partial and one qualified finish function; OFF OUTPUT, sibling reader, non-HC name, explicit PREC_F32, wrong2047row shape, and F16weight graphs contain neither. Unnamed external BLAS nodes are explicitly counted/logged and never used as dispatch evidence. The positive function identity is exact pointer equality to the registered Dsymbol key.

All fullmix/Sinkhorn-split/previous-pre collapse comparisons and unchanged FP64/extreme thresholds pass for amplitudes1/1e-6/1e8. OFF normalized values pass CPU RMS spots. Poisoned captured ON graphs include the unchanged suffix; two replays with different residual inputs pass full comparisons. Inputs/actualweights/base/previouscoefficients remain immutable and workspace refunds to zero. Scratch payload1638400B is the required kernel partial size from source and ISA, not an independently measured allocation delta. Provider snapshot used1904381952/physical1635946496B includes retained reference/negative graph buffers and pool admission; it is not peak scratch usage. No custom launcher/object is linked into this qualification executable.

ABBA twice,32calls/window, GPUevent and CPUbatchwall scopes match. Median OFF default-GGML stage4.42366648ms versus ON1.417683245ms gives3.12035×; rounds3.06888/3.15586. Complete HC pre6.3661232→3.203799725ms gives1.98705×; rounds1.98511/2.00165. CPUwall closely agrees. OFF keeps a normalized OUTPUT plane to guard fusion; this reference-output guard is explicit and the comparison is not a full PREP/model benchmark. Actual F32 checkpoint weights are retained; residuals are deterministic synthetic. No fullmodel run or further trace was performed.
