# Calibrated GCEA discriminator, eight compact GU experts

## Tool setup and limitations

Official retired ROCm/rocprofiler-compute README redirects to ROCm/rocm-systems. Sparse official source pinned stable `therock-10.1`, commit7da4302, ComputeProfiler3.9.0. Local executable `~/.cache/ds41-tools/bin/rocprof-compute --version` succeeds (source install labels dev); `--list-blocks gfx1151` succeeds. Private Python3.12.15 venv and requirements; vendoredPyYAML initialized. No root/system/toolstack writes. Requested path `~/.cache/ds41-tools/rocprofiler-compute` points to official superrepo project; retired checkout retained separately.

gfx115x roofline configuration explicitly excludes dedicated WMMA FLOP measurement: aggregate VALU metrics cannot substitute for BF16 matrix peak. GCEA source config does provide DRAM size32B increments and arbiter ratios. gfx1151 source counter budget is GCEA2.

CLI first attempt failed preGPU missingamdsmi. Matching official therock7.14.1 PythonAMD-SMI26.5.0 bindings+existingSDK libamd_smi.so.26 resolved import, but second CLI attempt failed preGPU missing unversioned librocprofv3-list-avail.so. No further CLI plumbing. Source formulas collected through already-working SDK7.14 direct interface instead. First direct4GCEAgroup exceeded hardware capabilities(error38/abort), no CSV; preserved. Corrected <=2GCEA/pass succeeded. Failed attempts are not numerical tests.

## Scope and measured results

GU executable is maintained eight-expert ablation: original experts48–55,128routes/expert, M2304,K5120,BM128/BN128; NOT full336experts/model. Select first `diagnostic_gu<0>` dispatch8 only, all checksum/independent-BF16 checks pass. Session44977 terminal0. Four separate passes collect read/write/cache and ALWAYS+BUSY/STALLED/STARVING. Variable profiled durations2.30–2.77ms; ratios are per-pass, never mixed raw denominators.

GU DRAM read159231872B,write8116576B at2.3894ms (~70.04GB/s total). GL2 request hits3238924,miss1333686 (~70.83% hit). Official ratios: SARB Busy2.824%,Stalled0.517%,Starving96.625%. These are arbiter event definitions, not exclusive compute-vs-memory wall fractions.

Parent-required calibration used existing `memory-roof-1000/stream`, exact2GiB read once/selectedfirst `stream_read` dispatch. Session26089 terminal0; four GCEA passes+one GU LDS group. Checksum exact. Measured DRAM read67126864*32=2148059648B versus expected2147483648B (+576000B,+0.0268%); duration8.933481ms→240.45GB/s, close to independently verified245.314GB/s sustained reference. Extra requests/noise exist; do not claim perfect operand attribution. Writes386208B exceed nominal5120B reduction output due request granularity/other traffic; not calibrated as exact useful write bandwidth.

Calibrated readroof SARB Busy11.097%,Stalled59.816%,Starving37.097%. BUSY is low even on the near-bandwidth roof, so LOW BUSY ALONE DOES NOT DEMONSTRATE UNSATURATION. The meaningful same-counter contrast is GU Stalled0.517%/Starving96.625% versus readroof59.816%/37.097%, together with the much smaller measured request rate. This supports an upstream delivery/latency/issue limit for this8expertGUcontrol, not a definitive fullmodel classification. Read/write mix and working set differ.

One target-specific LDS group on GU: `SQC_LDS_BANK_CONFLICT`73728, `SQC_LDS_IDX_ACTIVE`28237824, ratio0.2611%. SDK defines gfx1151 SQevents256/261, emulated/C1. No large bank-conflict signal in this control; NOT a generic32-bank assumption or direct LDS-utilization measurement. Separate architecture audit notes RDNA64bank model; no inference from CDNA addressing.

## Reproduction and formulas

`split.sh` and `calibrate.sh` retain exact SDK commands; outer execution used exclusive `~/.cache/ds41-gpu.lock`,120s timeout, LD_LIBRARY_PATH existingSDK7.14/provider+fixturelibs+/opt/rocm/lib. No build/tuning. All locks released; no pending jobs.

Official source references: `projects/rocprofiler-compute/src/rocprof_compute_soc/analysis_configs/gfx115x/1400_graphics_core_efficiency_arbiter.yaml` (size counts*32B;100*SARB/ALWAYS), `1300_l2_cache.yaml` (hit/(hit+miss)), `utils/mi_gpu_spec.yaml` (GCEA2 slots), `0400_roofline.yaml` (WMMA limitation). SDK `share/rocprofiler-sdk/config.yaml` specifies target counter events. No new performance or model-TPS claim.
