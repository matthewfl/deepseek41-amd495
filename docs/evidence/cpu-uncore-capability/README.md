# CPU-side physical-memory counter capability

Read-only capability check after the negative expert-group overlap control.
No GPU test, root command, module loading or runtime change was performed.
The question was whether Linux exposes a memory-controller counter independent
of the GPU cache/request-domain counters.

The current machine reports AMD family26/model112, kernel7.2.14-arch1-1.
CPUID leaf0x80000022 reports six core counters, eight Data Fabric counters and
**zero Unified Memory Controller counters**. The installed kernel header's
`cpuid_0x80000022_ebx` definition supplies these field positions. This is not
a measurement of bandwidth, nor proof that no other hardware interface exists.

`/sys/bus/event_source/devices` exposes neither `amd_df` nor `amd_umc_*`.
The `amd_uncore` module exists on disk but is not loaded. The current perf
paranoid setting is2. Core cache-fill events and IOMMU translation events must
not be substituted for total CPU+GPU physical DRAM bytes.

The [upstream Linux AMD uncore driver](https://github.com/torvalds/linux/blob/master/arch/x86/events/amd/uncore.c)
uses CPUID counter counts to construct its Data Fabric and UMC PMUs. This is
supporting source context, not verification that upstream master equals the
installed module. Loading the installed driver could expose Data Fabric PMUs,
but a family/model-specific event definition and calibration are still required
before interpreting any event as memory traffic. Do not import an EPYC event
number or byte multiplier merely because this CPU also uses Zen5 cores.

**Decision:** do not request root changes or start a counter experiment yet.
There is no qualified DRAM event mapping in this evidence. The memory table
must continue to distinguish logical tensor traffic, GPU request counts and
unmeasured physical DRAM bytes. If a documented Data Fabric event is found,
the next gate is driver exposure, then read-only, cached and large-footprint
read/write calibration before applying it to inference.

Reproduce the CPU-only probe:

```sh
cc bench/probe_cpu_uncore_capability.c -o /tmp/ds41-uncore-probe
/tmp/ds41-uncore-probe
ls /sys/bus/event_source/devices
modinfo amd_uncore
cat /proc/sys/kernel/perf_event_paranoid
```
