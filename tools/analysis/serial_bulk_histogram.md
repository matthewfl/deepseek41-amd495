Serial bulk occupancy diagnostic (untimed only)
==============================================

Set LUCE_DS41_SERIAL_BULK_HIST_DIR to a fresh directory before startup.
Optional LUCE_DS41_SERIAL_BULK_HIST_MIN_POSITION selects the first eligible
quantum starting at or after an explicit position (0..524288, default0).
This is process-once, at most one request/quantum,40 layers,1MiB GPU metadata
readback and2MiB JSON output (64KiB/file). It cannot arm an already running
process. Do not use an armed request as a throughput qualification.

Each serial-layerN.json records request hash, original quantum position,
actual layer slice position/rows, epoch, tile threshold, per-expert selected
counts and observed formats1/4/16. These are exact invocation counts, not
cumulative usage or an estimate from today's roster. KV-only/pruned layers
produce no file. A later request/quantum closes the claim; slot/cache-address
reuse cannot append to an older capture. Any diagnostic error logs once and
disables further capture without failing inference. Existing files are never
overwritten; use an empty destination and check the diagnostic log.

The hook runs after successful cached serial FFN computation, before HC post
or subsequent graphs may reuse scratch. It retains the already active version
lease, validates the unique bulk producer and bounds scratch extent, proves all
later graph nodes are only views/capture and nonaliasing, then fences and reads
only expert bounds + format bytes. It adds no graph marks, tensors, kernels,
weight/activation dumps, persistent payload owners, or admission credit. With
the env unset it returns before allocations, locking, synchronization or reads.

For each format separately derive counts n_e, descriptors ceil(n_e/BN), and
WMMA column rounding ceil(n_e/16)*16; BN is128 above the recorded threshold,
otherwise64. Both kernels already skip whole16-column tail fragments, so BN
staging padding is not equivalent to padded WMMA work. Counts are sufficient
for shape/descriptor replay, but not exact token co-occurrence, activation
values, actual memory traffic or measured occupancy. Keep those limits on any
padding/weight-reuse claim. Source-counter probing remains needed to separate
VALU decode, LDS, WMMA issue and off-chip traffic.

CPU test: ds41-serial-bulk-histogram, including actual graph-tail metadata and
error isolation. No actual backend/GPU execution is implied by the CPU tests.

Real-hook synthetic GPU qualification (explicitly coordinated only):

    DS41_BULK_HISTOGRAM_TEST=1 build/fast-server/ds41-gpu-bulk-ffn 256 256 64

Or select CTest ds41-gpu-serial-bulk-histogram under the shared GPU lease.
This gated mode uses the real mixed1/4/16 BULK_FFN producer, then the production
histogram dump function. A shared owner of the actual HIP weight allocations
is the sole payload owner during readback. The test parses JSON and compares
counts/formats with input IDs, checks actual scratch-address alias rejection,
unsupported graph-tail rejection, unchanged graph marks/pointers, duplicate
claim/no later quantum capture, and keeps the dump directory printed in output.
Set DS41_BULK_HISTOGRAM_ALL_LAYERS=1 to exercise40 layer files with the same small
synthetic producer. These tests qualify the hook, not full-model throughput or
production request ownership, and must not run beside serving GPU work.
