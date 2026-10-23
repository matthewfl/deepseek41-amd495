# Read-only gfx1151 power metrics audit

The observed approximately 54 W PPT and 1.6–2.0 GHz busy clock justify collecting limiter deltas. They do **not** establish a configured 54 W limit or a BIOS misconfiguration. No settings, workloads, GPU tests, or builds were changed for this audit.

## Primary ABI and interpretation

Linux [gpu_metrics_v3_0](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h), [SMU14 population](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/smu14/smu_v14_0_0_ppt.c), and [firmware interface](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu14_driver_if_v14_0_0.h) provide the definition. This machine runs 7.2.9-arch1-1; the consulted source is upstream master, not a verified exact packaged-kernel revision. The actual sysfs header is size=264, format=3, content=0; natural C alignment of the definition also produces exactly 264 bytes.

Little-endian offsets in `/sys/class/drm/card0/device/gpu_metrics`:

| Offset | Type | Meaning |
|---:|---|---|
| 4,6 | u16 | GFX/SOC temperature, observed centi-Celsius |
| 42 | u16 | Raw filtered GFX activity; firmware-version-dependent scaling |
| 112 | u32 | Socket power, mW, APU+dGPU used for PPT/STAPM |
| 120,124,128,132 | u32 each | APU, GFX, dGPU, all-core power, mW |
| 168 | u16 | Psys, mW; narrow representation |
| 170,172 | u16 | STAPM fields: unsupported here, both 65535 |
| 174 | u16 | Filtered GFX frequency, MHz |
| 224 | u16 | Infrastructure-enforced GFX maximum, MHz |
| 228 | 7 x u32 | PROCHOT, SPL, FPPT, SPPT, core/GFX/SOC thermal residency counters |
| 256 | u32 | Filter alpha time constant, microseconds |

The SMU getter copies SocketPower for both current/average socket power, so hwmon PPT is not a GFX-only wattage. The v3 getter never populates either STAPM field: 65535 must not be interpreted as a 65.535 W configured limit. No writable power-cap attribute was exposed in this device's hwmon directory. GFX maximum read 3000 MHz, which does not promise a sustained loaded clock.

The firmware documents residency counters as increments in PM_TIMER cycles when that limiter was engaged. These are accumulated counters, not instantaneous flags or percentages. Compute unsigned 32-bit deltas; do not infer a fraction of wall time without the timer frequency. The metrics ABI does not export the MetricsCounter denominator. Nonzero historical values alone cannot identify a particular request.

## Actual samples and evidence limit

The profile had already ended when the first successful decode was obtained. That sample had GFX activity zero, socket/APU 8370 mW, GFX 153 mW, all-core 657 mW, GFX 615 MHz, enforced maximum 3000 MHz, and filter alpha 1000000 us. Thus it is an idle sample, not evidence of active throttling.

Two later samples one second apart (Unix ns 1792740372147039883 and 1792740373148191973) remained idle, socket 7077 then 6494 mW, GFX 0 mW and 600 MHz. Both had identical counters: PROCHOT 0, SPL 15687840, FPPT 32894038, SPPT 18650268, core thermal 400143, GFX/SOC thermal zero. Power limiters have genuinely engaged historically; these samples do not establish when. The existing profile clock JSONL lacks these counters, so the historical profile cannot supply the missing attribution.

The next already-planned qualification/profile should collect this binary table alongside existing clock samples, including a pre-load baseline and phase timestamps. SPL/FPPT/SPPT growth during sustained busy approximately 54 W operation, without thermal counter growth, would support investigating the platform's power policy. If no such deltas occur, lower clocks may reflect workload/occupancy instead. BIOS or power-setting changes are not warranted from the currently available measurements alone.
