# Raw SMU DRAM field calibration

One authorized unchanged-device-code calibration, private fixture only. Device prefix matches frozen cache-request-domain source and entire linked GPU .text is byte-identical to its frozen HSACO (SHA256 b2bfa07cbe453624f09cca5ca777dcb9f21e7ac4cf28d036d832068952773974). Original load/cache bits preserved. Host extension adds sustained duty control and independent CPU modulo64 checks of every640output words, plus aggregate checksum. GDB returned0/normalexit; all four phase oracles passed. No settings, production runtime, or memory policy changes.

2GiB large and64MiB reuse allocations are initialized before4s GPU-idle baseline; four6s phases follow: large16GB/s, large40GB/s, saturatedlarge, and64MiB repeated64times/launch. Every launch records logical bytes, GPUeventtime and monotonic call bounds; host throttling sleeps to cumulative byte deadline. HIP events isolate kernel execution; duty rates include host gaps/sleep. One shared flock covers sampling and whole GDB process. Compile max32 budget, no retry or variant.566samples at50ms retain all264raw bytes as hex, read-only sysfs. First2s after each phase transition are discarded. Baseline has2s retained; each workload has at least4s retained.

| Phase | Retained logical duty GB/s¹ | Kernel event logical GB/s | Raw read mean | Raw read median | Raw read range |
|---|---:|---:|---:|---:|---:|
| Idle |0|—|295.85|292.5|270–335|
| Large16 |15.9439|204.8170|16129.30|16102|13913–17564|
| Large40 |39.5958|195.7405|39583.62|39684|36685–41101|
| Large saturated |241.8425|244.8730|39245.85|40865.5|21398–46728|
| Cache64MiB |770.1377|780.3567|23697.81|20190.5|16942–46414|

¹Whole calls entirely inside retained wall interval; excludes boundary-crossing calls and therefore a lower bound. analysis.json reports boundary omission bounds. Eventrate and duty denote logical reread bytes, not measured physical DDR traffic. Raw write means105.16/116.81/119.01/190.43 for workload phases; no write-throughput calibration attempted. GFXclock changes with duty, retained in every sample.

The low-range read field closely tracks controlled16/40GB/s logical stream duty in this fixture. High-range interpretation fails: saturatedlarge does not produce a representable245000MB/s value, nor clamp at65535. Wrapped reporting and filter dynamics remain possible; no unwrapping, scale correction, channel multiplication or DDR bandwidth claim is applied.64MiB reuse shows that logical load throughput is a different domain. One-second filtering leaves transition history even after2s; cachephase read range includes the decaying saturated-phase history. This calibration qualifies low-range responsiveness; it does not calibrate absolute high-range physical bytes or utilization.

Source ABI audit uses SHA-qualified upstream master files (exact running7.2.14 kernel source identity unproven): [kernel ABI](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h), [firmware interface](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu14_driver_if_v14_0_0.h), [driver copy](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/smu14/smu_v14_0_0_ppt.c). v3_0 native size264/alignment8 matches observed header(264,3,0); DRAMread/write offsets94/96 u16, driver timestamp104, GFXclk174, filter256. Firmware SmuMetrics_t size272, DRAMread/write142/144 u16; driver copies fields directly. Both headers document MB/sec, but specify no overflow behavior or scope rule. Filter1000000us in every observed sample.

Reproduce source/build: bench/prepare_dram_sensor_calibration.py; authorized run wrapper bench/run_dram_sensor_calibration.py; offline analysis bench/analyze_dram_sensor_calibration.py ARTIFACT. Artifact ~/.cache/ds41-runs/dram-sensor-calibration-v1 retains commands, binary/HSACO/.text, ISA, logs and hashes. Repository evidence includes raw samples and full GDBcall journal, so power/throttle can be decoded offline without rerun. No inference performance claim.

## Offline power and throttle observations

Root independently decoded the retained raw table, with no new GPU run.
[Power/counter census](power-counter-analysis.json) uses the same retained
phase windows. Saturated large reads report52.50W mean socket/APU power and
22.31W GFX power; cache-heavy reads report53.64W and30.34W respectively.
These are filtered firmware estimates with different sensor scopes, not
instantaneous energy or a breakdown of all unreported components.

The raw fast-PPT throttle counter advances by3909 and3915 in those retained
windows, while the three recorded thermal-throttle counters have zero deltas.
This is evidence that firmware records fast-PPT engagement during these loads.
The PM_TIMER conversion and update semantics are not calibrated here, so no
residency percentage, thermal/power causal performance attribution or clock
normalization follows. In particular this cannot explain the earlier GU/down
overlap regression by itself. Power mode remains unchanged.

Reproduce: `python3 bench/analyze_gpu_metrics_v3_power.py docs/evidence/dram-sensor-calibration --output /tmp/gpu-power-counters.json`.
