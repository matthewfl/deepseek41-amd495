# Documented UMC controls respond on this AMD 495

The user ran the bounded root response tool. All 16 selected UMC counters
responded during two CPU reads of a 256 MiB buffer. Their saved controls and
counters were restored exactly; readback verification and the write journal
report no errors. The test took 1.225 seconds including restoration.

An independent receipt audit checks that every attempted address belongs to
the fixed documented slot-0 set and that all 16 deltas are positive. Only
documented controls were used; HWCR was not accessed. Raw receipts and the
[audit](audit.json) are retained here. No privileged command was run by the agent.

This is **not yet physical-DRAM byte calibration**. The window includes CPU
background traffic and counter read/stop overhead. CAS bytes/count, direction
masks, GPU coverage and cache effects still require known-traffic calibration.
The next suite will combine calibration and selected-kernel measurements in
one bounded root invocation, running all GPU code as the ordinary llm-server
user and restoring counters on completion or handled failure.
