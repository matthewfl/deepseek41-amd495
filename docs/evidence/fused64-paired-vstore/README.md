# Paired V-transpose stores in the current fused64 consumer

Compile-only one-change attention control. A new
[upstream attention change](https://github.com/Luce-Org/lucebox/commit/245801f0a226bfca08641bb568c38234b85a1344)
provides the lead; the implementation here uses our existing MIT-licensed DPP
helper and current F16 kernel, without upstream quantization or partition changes.

The current authenticated fused64 trace executes 640 V halfword stores per
working wave over 40 tiles, plus 40 validity stores. Each thread fetches adjacent
dimensions for one key, then scalar-writes the transposed plane. Adjacent lanes
own adjacent keys and the same dimension pair. Exchange their packed source bits
with DPP; even lanes write one packed key pair for the even dimension and odd
lanes one for the odd dimension. This changes no floating-point operation,
selection, source fetch, visibility, output layout, owner or LDS layout.

The CPU proof reconstructs all 8,192 halfwords of a complete V tile with unique
writers, correct byte selectors and aligned 32-bit destinations. The same
mapping covers odd/invalid final keys by copying the existing zero payload;
GPU mask/output/guard checks remain required. There is no new global buffer.

`bench/prepare_fused64_paired_vstore.py --output NEW --compile` builds the isolated
header in **0.82 seconds**. Both baseline/candidate have 57,632-byte LDS, zero
private/spills, 28 SGPRs and the same 16 static WMMA instructions. Logical VGPRs
are 188→189 while both descriptors retain the same encoded 192-word allocation.
Candidate emits eight DPP exchanges and no LDS shuffle instructions. The compiler
combines its V writes into four `ds_store_2addr_b32` instructions, replacing 16
scalar halfword writes in the repeated body; the one validity halfword write
and four wide K/score stores remain. Whole-function static entries rise
1,071→1,079: this is a staging/service hypothesis, not fewer total instructions.
No achieved occupancy or bandwidth gain is inferred from metadata.

**GPU numerical and timing tests have not run.** The actual ELF code object is
`candidate-hip-amdgcn-amd-amdhsa-gfx1151.out`; `kernel.hsaco` is the driver's
packaged bundle and must not be confused with the raw ELF during identity checks.
[Resource gate](resource-gate.json) pins the actual ELF and source.

Before timing, retain the qualified current consumer as the baseline and check
full F32 outputs bitwise for complete, partial, empty and invalid selections,
raw128/zero histories and both Q layouts, with unchanged FP64 tolerances and
input/output guards. Run model-free under GDB/shared GPU flock. Require >=1.20x
complete matched consumer or whole-attention gain, positive in both ABBA rounds,
before integration. No geometry/padding/precision/partition sweep is proposed.
Final whole-operator and four-stream checks would still be necessary afterward.
The current traced consumer share is about 81.09/1043.48 seconds; even a
hypothetical 2x there saves only about 40.54 seconds, not the whole target gap.

## Completed model-free current-module comparison

The host loads the authenticated production ATT code object as the baseline,
not its newly compiled clone. Baseline `.text` SHA256
`25c2e17668b9c3f32ecd18a368b0ee7ae01584c4d4c33860c6737000c4f9a3f1`
closes against the retained production receipt. Actual runtime mappings match
pinned libraries; source/module pins are unchanged. Both GDB inferiors exit
normally. The first prepared host was replaced before any GPU execution to make
synthetic raw/compressed positions explicitly causal; v2 is the executed artifact.

Eight numerical cases pass before timing: rows1/3/17 with mixed retained counts
0,1,7,15,16,17,31,127,511,512 and deliberately invalid selected IDs, each with
raw128/zero history; then full2048-row/raw128 and raw0 with512 entries. Every
complete F32 output array matches production bitwise, is finite and has no
unwritten poison. All eight allocation guard pairs and all six immutable input
snapshots pass before/after. Each case retains32 independent FP64 spots and
original NMSE<1e-4/maxabs<1e-3 bounds. Full-size errors are below8.30e-9 NMSE and
1.91e-6 maxabs. Numerical-only process time is2.07seconds.

The full raw consumer uses prepacked head-major F16 Q, 64 heads/512 dimensions,
65536 compressed backing rows and causal synthetic selected IDs at the128k
frontier. This deliberately does **not** qualify GGML Qpack, the original input
layout adapter, inverse-RoPE, graph capture/provider admission or whole serving.
Those would be followup gates only after a material component gain. Synthetic
mask/ID robustness cases are not claimed as actual model route captures.

|2048-row complete consumer, ms/call|Current|Paired store|Current/candidate|
|---|---:|---:|---:|
|Raw128 + selected512|14.5718|14.4905|1.00561x|
|Raw0 + selected512|12.5761|12.1101|1.03848x|

Each arm has three seconds warmup, followed by two ABBA rounds with >=one-second
event windows. Main-case round ratios are1.01366/0.99771; raw0 ratios
1.02273/1.05408. Both full outputs and owners pass again after timing. The timed
process takes30.09seconds. The >=1.20x both-case gate fails; the main population
has only a noise-scale difference with one round negative.

**Close this fixed paired-store control without integration, padding/geometry
variants or a model run.** The intended store reduction is real, correct and
resource-neutral, but it does not remove a large enough complete-consumer cost.
The upstream mechanism was worth checking against our actual scalar staging;
it is not a transferable20% server improvement. The qualified server baseline
remains **569.632 TPS**, below the1000-TPS target.

Reproduce using `bench/prepare_fused64_paired_vstore_host.py DEVICE_ARTIFACT
--output NEW_HOST`, then `bench/run_fused64_paired_vstore.py NEW_HOST`. The runner
holds the shared GPU flock, validates all numerical cases before timing,
retains actual runtime maps, refuses log overwrites and caps each GDB process at
120seconds. Payload highwater of the full-size fixture is744,661,248bytes plus
4096 guard bytes and unmeasured module/driver state; it is not a production
workspace receipt. No precision, expert policy or power-mode change occurs.
