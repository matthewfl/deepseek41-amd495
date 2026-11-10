# Four dense children: unprivileged protocol and oracle qualification

**PASS, no hardware-counter data collected.** Original process handle78321
terminated0; controller elapsed15.057s. Shared GPU flock was released. All four
GDB inferiors exited normally and no child was left running. No root operations,
MSR access, fake hardware samples or synthetic calibration-gate inputs occurred.

The exact `dense-umc-phase-v2/jobs.json` children from the
[source/build gate](../dense-umc-phase-source/README.md) executed as UID1001,
using current GGML02bc and installed ROCm7.2.4. Each produced exactly two ordered
READY/GO/DONE/ACK phases, followed by PASS. The controller checked expected phase
names/order, positive finite event times, repeat counts, completion fields,
normal GDB termination and every source/binary/DSO pin before/after each child.

| Child | Full output elements | Unequal reference words | NMSE | FP64 BF16 sample maxabs | Normal GDB exit |
|---|---:|---:|---:|---:|---|
| Q_B native |67,108,864|0|0|0|yes|
| Q_B locked mapped |67,108,864|0|0|0|yes|
| OutputB native |10,485,760|0|0|0|yes|
| OutputB locked mapped |10,485,760|0|0|0|yes|

Each child checked the graph F32 and isolated GEMM BF16 outputs, immutable
original/converted operands and trailing4KiB pool guard before phases and after
ACKs. PASS followed physical freeing and zero bank accounting. The independent
reference uses CPU-decoded BF16 operands plus separate GPU GEMM and64FP64 spots.
These are deterministic synthetic payloads, not full-model quality observations.

`qualification.json` preserves per-job commands/PIDs/pins and monotonic protocol
events; logs retain exact actual library maps, pointer attributes, quality lines
and GDB normal exits. The event durations/repeats prove phase execution; they
are not a measured physical-memory-bandwidth or new performance claim. The
calibrated root UMC experiment remains a separate parent-reviewed execution.

The established final PASS fields are `inputs_immutable:true`,
`physical_bank_refunded:true`, `full_output_words`, `FP64_spots:64` and
`pool_guard_bytes:4096`. Numeric and guard assertions precede PASS. These are
qualified exact binaries; adding differently named reporting fields should not
silently change their pinned identity.

Reproduce qualification with `bench/qualify_dense_umc_protocol.py --run --jobs
~/.cache/ds41-runs/dense-umc-phase-v2/jobs.json --output NEW_DIRECTORY` only in an
explicitly scheduled GPU window. No additional qualification is queued. Raw
artifact: `~/.cache/ds41-runs/dense-umc-qualification-v1`.
