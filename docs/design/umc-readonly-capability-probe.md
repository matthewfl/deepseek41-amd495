# Read-only UMC counter visibility probe

We need to distinguish traffic reaching physical DRAM from requests satisfied by
Strix Halo's memory-side cache (MALL). GPU request counters and Data Fabric
coherent-station counters do not make that distinction. A UMC counter could,
but its accessibility and byte conversion must be established first.

This is a future root step, not an instruction to run it during the active
benchmark. No privileged operation has been performed for this preparation.
The current user must not be granted access to the MSR device.

## First step: read four documented endpoints

After the benchmark has stopped, the proposed commands are:

```sh
sudo modprobe msr
sudo python3 /home/llm-server/ds41-adaptive-runtime/tools/probe_umc_msr_readonly.py --output /home/llm-server/ds41-adaptive-runtime/state/umc-msr-readonly.json
```

The JSON path must not already exist. The script requires CPU0 to be online
and identify as AuthenticAMD family26 model112 (Family1Ah Model70h). It opens
only `/dev/cpu/0/msr`, with `O_RDONLY`, and reads each endpoint once:

|Register|Address|
|---|---|
|First UMC control|`0xC0010800`|
|First UMC counter|`0xC0010801`|
|Last documented UMC control|`0xC001087E`|
|Last documented UMC counter|`0xC001087F`|

It performs no MSR writes, counter programming, HWCR accesses, module loading,
permission changes or external command execution. An access error, EIO or
short read is terminal; later registers are not attempted. A partially completed
probe is recorded in JSON. Exit2 means failure; exit0 means only that the four
reads succeeded. Zero values do not establish implemented or enabled counters.

The output includes the script hash, kernel, CPU identity, exact PPR identity/hash
and prior unprivileged CPUID receipt. It does not execute CPUID anew. The retained
CPUID80000022 result reports eight DF counters and zero advertised UMC counters;
ECX is0000ffff. That combination does not establish a usable Linux UMC PMU.

The matching AMD PPR57930 Rev3.00 documents these endpoints and control layout
on pp238–240. Its cached PDF SHA256 is
`f16ccd11834e5b153a716fe8b7da4867344697403c7d35e4f499cabe6d9dee39`.
The script's endpoint reads do not assume server-specific DF channel mappings.

## Why successful reads are not enough

[The original Strix Halo investigation](https://chipsandcheese.com/p/evaluating-the-infinity-cache-in)
separates coherent-station traffic from UMC traffic. Its
[Strix-specific source](https://github.com/clamchowder/PmcReader/blob/0e5ef909cd8b8dbe659cb6d71cb32ae2236a67b5/AMD/Zen5DataFabric.cs)
uses16UMCs with four counter slots each despite zero CPUID-advertised UMC count.
It programs CAS event0x0a and interprets each CAS as64bytes. This is a useful
hardware-specific calibration lead, not qualification of this machine.

That source also sets HWCR bit31. Our exact PPR labels HWCR bits32:31 reserved.
**Do not copy that write.** If documented control operations alone do not make
counters respond, stop and investigate; no undocumented enable or address scan
is authorized by this plan.

## Contract for a separately reviewed later calibration

No write mode is implemented. It must not be added or run until the read-only
receipt is reviewed and a bounded calibration is explicitly accepted.

A later tool would first inspect every slot it intends to use, establish that
it is free, and save its control and counter state. It must not replace an enabled
counter or compete with an existing profiler. It would use a fixed reviewed slot
per UMC and documented control fields only. Enable is bit31; read/write mask
bits9:8 select both(0), exclude writes(1), or exclude reads(2). Event0x0a and
64bytes/CAS remain hypotheses to verify against known traffic.

All controls and saved state must be restored on normal exit, exception,
SIGINT and SIGTERM. The measurement must run in an exclusive maintenance window;
if safe restoration cannot be guaranteed, do not program the counters. Do not
change HWCR, boot settings or device permissions. Record every attempted register
operation and stop on the first failure or nonresponsive counter; never retry
with guessed encodings.

The short qualification should measure an idle interval, a known-byte large
GPU-read stream, a known-byte write stream, and a cache-reuse control. Preallocate
and initialize buffers outside the measured window. Compare all16UMCs, direction
filters, elapsed time, count linearity and known-byte totals. Charge read-for-
ownership and writeback effects where applicable. Require valid GPU numerical
checks, quiet background and complete reset/restoration receipts. A repeatable
64B-per-count match for large streams, plus a lower DRAM count for cache reuse,
is needed before interpreting counts as physical DRAM traffic. No extrapolation
from an accessible register or an unchanged zero count is valid.

Only then would per-stage FFN measurement become useful: report read/write GB,
matched GPU duration and GB/s separately, with counter scope and background
uncertainty retained. This document establishes no new bandwidth or TPS result.
