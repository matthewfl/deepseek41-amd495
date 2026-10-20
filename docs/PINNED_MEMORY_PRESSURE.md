# Resident memory and host pressure

The expert residency invariant is independent of Linux swapping. Ordinary expert
promotion eviction must preserve one resident tier per expert. Severe host
pressure can relax that coverage only through the pool's explicit pressure API.

`src/hip/mapped_weights.hip` already used HIP host registration. HIP registration
normally pins host pages for GPU access; lack of Linux `VmLck` alone was **not**
evidence these registered weights were swapping. No previous swapped-weight
measurement was collected. The explicit `mlock` now provides an additional
Linux-visible guarantee for admitted mapped expert ranges. It runs before HIP
registration, fails closed, and survives until the last DLPack tensor reference
is released. It does not lock the whole interpreter or checkpoint, disable swap,
or duplicate resident weights. Existing pool reservations bound admission;
`MappedFileBytes` remains a low-level primitive requiring a caller budget.

The per-library locked-byte counter charges page-aligned mapped ranges, including
DLPack owners whose creating handle has closed. This is a **subset** of pool
host-mapped resident memory, not a second payload allocation. Do not add it to
pool residency or add HIP GTT to system RAM on this UMA machine. Torch allocator
statistics do not include these externally mapped payloads. Small transient C++
read staging remains pageable and bounded by existing CPU cache/chunk limits;
it is not the serving-resident expert store. Dense tensors allocated on the
HIP device retain their existing device-allocation ownership.

The host has unlimited soft/hard `RLIMIT_MEMLOCK`; no root change was required.
A tiny actual test observed `VmLck` rise from 0 to 69,632 bytes for a 65,536-byte
unaligned payload, persist after handle close, then return to 0 after tensor
release. A forced zero memlock limit raised an error and left zero retained
mapped locks. Its process `VmSwap` was 0. This does not establish complete model
residency, prove no HMM migration, or measure sustained throughput.

`LinuxMemory` now reports per-process `VmLck`/`VmSwap`, cgroup v2 memory PSI and
high/OOM events alongside global PSI and ancestor memory limits. Historical OOM
counters do not trigger repeated eviction; only increments after the first
sample do. Moderate `some` PSI or new `high` events pause admission/promotions
and reduce the optional budget. Physical reserve deficit, `full` PSI >=1%, or a
new OOM event marks pressure severe. Missing telemetry still fails closed for
new work and does not itself authorize baseline destruction.

`MemoryController` calls `pool.handle_memory_pressure(severe=..., target_bytes=...)`
before applying its budget. The pool owns the rare/old expert selection, leases,
retirement events, and coverage-loss reporting. The pinned-memory controller
does not select experts or convert formats. After integration, tests must still
verify a complete baseline remains loaded under ordinary pressure and that
strong pressure really releases only eligible idle experts.

Evidence: `records/mapped-pinning.log`, `experiments/check_mapped_pinning.py`,
`tests/test_pressure.py`. The GPU check uses `build-pressure/libds41_mapped_weights.so`
and the suite flock, avoiding any overwrite of a library loaded elsewhere.
