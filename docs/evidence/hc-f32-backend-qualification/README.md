# Backend F32 HC qualification: first identity observer failure

Frozen v1: `~/.cache/ds41-runs/hc-f32-backend-qualification-v1`; original handle34369, GDB inferior604140 exited1 via caught host exception. All source/weight/runtime/artifact pins agree before/after. Shared lock is released.

All three amplitude cases1/1e-6/1e8 passed unchanged full mix/Sinkhorn split/previous-pre collapse comparisons and128 FP64 plus OFF normalized CPU spots before capture. Normal mix NMSE6.5416e-12, small7.18397e-12 OFF/5.54154e-14 ON FP64, large8.09627e-12 OFF/4.73079e-14 ON FP64. No timing or full refund gate was reached.

The first OFF graph capture exposes the RMS kernel name, but HIP `hipKernelNameRefByPtr` returns null for a BLAS kernel node. The fixture explicitly throws `kernel identity available`; this receipt does not claim fusion dispatch verification, successful capture qualification, or performance. The frozen failure is preserved without a retry.

Read-only inspection shows the candidate exports registered host-function pointers `ds4_hc_f32_partial/finish` and their `__device_stub__` functions. A proposed host-only repair would qualify those pointers/names first and compare captured function identity directly, while explicitly logging unrelated unnamed BLAS nodes. This requires root review before any subsequent run.
