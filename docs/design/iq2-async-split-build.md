# Split build for the asynchronous GU control

The qualified baseline need not be recompiled. `prepare_async_ring_module_control.py` copies its existing complete HSACO and frozen libraries, verifies hashes in the generated plan, and resolves the original baseline symbol with `hipModuleGetFunction`. The eight baseline arguments retain their original ABI. The candidate has the same arguments plus persistent status. `hipModuleLaunchKernel` launches256/384 threads respectively.

The small candidate CU builds independently with hipcc `--genco`; the host is a separate ordinary HIP TU linked to the frozen CPU quant implementation. Host/status fixes therefore avoid all unchanged MMB templates. The generated host retains deterministic weights/IDs/X, tail97/64/128, full raw-F32 G/U comparison, FP64 spots, persistent protocol status and ABBA windows. No mathematical expression or output boundary changes.

Prepared artifact: `~/.cache/ds41-runs/iq2-async-module-source/plan.json`. This is source preparation only: no compilation or GPU execution has occurred. Candidate compilation, module ABI, and full numerical equivalence still require qualification under the shared lock before this runner can replace the original. The baseline HSACO copy is byte-identical, including its complete `.text`; module execution equivalence must also be checked. No speed claim is made for the unbuilt runner.
