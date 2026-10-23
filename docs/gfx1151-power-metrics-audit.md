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


## Bounded active follow-up

A later authorized model-free probe used the existing `build/server/ds41-bench-mixed-ffn` binary with `DS41_PROBE_N=1024`, no other probe overrides, under the shared GPU flock. The inspected source has no CLI; it generates IQ2_XXS gate/up and Q2_K down payloads, runs three warmups and seven measured whole-FFN graphs, and validates finite output. No model or build was needed. Its native device implementation is production ROCm, not the rejected FP4 prototype. Reproduction: `flock /home/llm-server/.cache/ds41-gpu.lock python3 tools/diagnostics/sample_ffn_power_probe.py` (script uses absolute workspace paths and a 25-second child-process bound).

The process completed normally in 11.02 seconds including polling/after sampling, median 206.401526 ms, minimum 205.047086 ms, finite=true, output FNV64 b7f9a16d883d85e0. The binary SHA256 was `5b2cac40817079e3700427e4aa4e8077ce81d3a737cc07485f51e809f935d5a2`. Raw table bytes and parsed samples are preserved in [the evidence JSONL](evidence/gfx1151-power-probe-2026-10-23.jsonl); the complete original benchmark output remains `/home/llm-server/.cache/ds41-runs/ffn17/power-probe/benchmark.log`.

| Phase | Busy % | Socket W | GFX W | Averaged GFX MHz | Enforced GFX max MHz | FPPT counter |
|---|---:|---:|---:|---:|---:|---:|
| Before | 0 | 7.246 | 0 | 600 | 3000 | 32894038 |
| Running | 67 | 44.687 | 20.005 | 1534 | 2243 | 32895089 |
| Running | 88 | 50.607 | 27.959 | 1846 | 1895 | 32896090 |
| After | 14 | 14.205 | 4.478 | 803 | 3000 | 32896203 |

FPPT increased by **2165** ticks; SPL, SPPT, PROCHOT, and all three thermal counters had zero deltas. GFX temperature at the two busy samples was 37.00/36.50 C. The enforced GFX maximum fell during limiter engagement and returned to 3000 MHz afterward. Fast PPT therefore **actually engaged during representative FFN execution**. This is materially stronger than the earlier historical-only evidence and supports investigating the platform power policy. It still does not establish an exact configured 54 W cap, the cap's BIOS source, how an advertised 120 W platform value relates to this socket rail, or an achievable throughput gain. The short active interval and one-second power filter also prevent treating these sampled watts as a precise limit. No timer-derived percentages are asserted.


## Counter order and available configuration queries

Counter order was independently rechecked against **both** `struct gpu_metrics_v3_0` and the SMU14 getter's assignments: offset 228 PROCHOT, 232 SPL, **236 FPPT**, 240 SPPT, 244 thermal core, 248 thermal GFX, 252 thermal SOC. The changing third word is therefore fast PPT, not SPL. Earlier informal summaries listing only SPL/FPPT/SPPT omitted the preceding PROCHOT word; they were not an alternative offset layout. Every evidence sample retains all 264 original bytes as `raw_hex` so the interpretation can be independently reproduced.

Read-only platform identification: GMKtec EVO-X5 Pro, board EVO-X5 Pro, American Megatrends BIOS `EVO-X5 Pro V1.01`. No serial number or memory contents were read. `amd_pstate/status` is active; CPU0 scaling governor is powersave, EPP balance_performance; GPU `power_dpm_force_performance_level` is auto. The CPU governor name alone does not identify the APU PPT or imply an incorrect configuration. Both legacy ACPI platform_profile paths and `/sys/class/platform-profile` entries were absent; neither `powerprofilesctl` nor `ryzenadj` was installed. AMD-SMI 26.2.2 / ROCm 7.2.4 `static --limit --json` returned N/A for both PPT0/PPT1 min/max/socket limits. Thus the existing unprivileged interfaces did not reveal a numeric long/fast PPT setting.

Useful read-only commands, safe to repeat without changing policy:

```sh
cat /sys/class/dmi/id/{sys_vendor,product_name,bios_version}
cat /sys/class/drm/card0/device/power_dpm_force_performance_level
cat /sys/class/drm/card0/device/hwmon/hwmon*/power1_{label,average,input}
/opt/rocm/bin/amd-smi static --limit --json
cat /sys/firmware/acpi/platform_profile{,_choices}
```

The next actionable configuration check is the manufacturer's documented BIOS/platform power mode and its numeric fast/slow PPT settings, recorded without changing them. No existing OS performance-profile switch was available to test. If an authorized later comparison changes a documented supported platform mode, use the same bounded probe and full qualification with all clocks, limiter deltas, temperature, power, and precision settings recorded; perform it only when serving/testing is idle. Do not write arbitrary SMU registers, infer wattages from unsupported sentinels, or assume forcing a GFX clock removes a socket power limit. This audit changed no hardware or OS settings.


## Manufacturer power modes

The [manufacturer specification](https://www.gmktec.com/products/gmktec-evo-x5-pro-amd-ryzen-ai-max-pro-495-ai-mini-pc) checked on 2026-10-23 lists Silent at 54 W, Balanced at 85 W, and Performance at 120 W sustained / 160 W peak. It also explicitly lists a physical P-MODE button selecting Silent / Balanced / Performance. Read-only DMI identifies this host as GMKtec EVO-X5 Pro, BIOS EVO-X5 Pro V1.01, matching the product.

The observed approximately 54 W PPT during earlier prefill, plus actual FPPT engagement in the bounded FFN probe, makes the selected physical/firmware power mode a concrete next check. These facts do not prove Silent is selected: the exposed metrics still do not return its configured wattage. Ask the owner which mode is active before changing anything. Do not press the button or change a power setting during a timed run. There is no reason to invent SMU register writes or install an unsupported power-tuning utility for this initial check.

A normal untraced arena qualification is now running with unchanged hardware settings, with raw power-table samples recorded once per second at `~/.cache/ds41-runs/decode17-normal-arena-fixed-q4-final/power-metrics.jsonl`. Its results, rather than the diagnostic profile, must establish current TPS. If the owner changes to a documented higher mode after that run, repeat the same component probe and HTTP qualification; do not predict that increased power translates proportionally into TPS, especially for bandwidth-bound kernels.
