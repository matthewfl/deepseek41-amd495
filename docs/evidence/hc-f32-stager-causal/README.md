# First-boundary HC numerical diagnosis

Diagnostic only, not qualification. Host compile65223 and paired GDB18237 completed; both processes returned1 at unchanged existing gates. No performance measurements. Artifact: `/home/llm-server/.cache/ds41-runs/hc-f32-stager-causal-v1`.

Both arms use the SAME older3408-derived backend bank (candidate DSO SHA9d811cd8301212ae9b3ddf8664b4d897349d30506c57e41bfac7ffafb20a508a), not the current selector MMB bank. The test retains the HC mix allocation, exports intermediates, and exports failed ON canonical residual before the existing gate. No device code or thresholds changed. Actual cached block0 attention HC weights are reused for both roles/layers. Geometry is two members, two layers,2048+2048+6; packed4096/tail12.

|Boundary (OFF vs ON)|NMSE|maxabs|
|---|---:|---:|
|Attention input and collapsed input|0|0|
|Attention mix|4.0032e-12|8.9645e-5|
|Attention Sinkhorn split|2.8991e-14|5.2899e-7|
|FFN collapsed input|6.4052e-14|2.6822e-7|
|FFN mix|3.3788e-12|1.1158e-4|
|FFN split|1.2154e-14|3.5763e-7|
|Routed FFN output|3.2003e-7|0.0078843|
|Finished canonical residual|1.4477e-7|0.0031540|

Thus the large error increase occurs between the FFN input and output, rather than in HC mix/Sinkhorn/collapse. This does not yet distinguish routing changes from activation quantization or another FFN amplification mechanism. The synthetic fixture is not a model-quality test.

Independent FP64 RMS+dot spots use64 uniformly spaced tokens ×24 coefficients per role, all20480 components, epsilon1e-6 (fixture weight default). ON mix NMSE is1.46e-14/1.42e-14 (attention/FFN); OFF is6.61e-12/3.15e-12. The fusion is closer to FP64 at these sampled points. This supports F32 reassociation as the source of small initial differences; it does not prove downstream model quality.

Both baseline constructors use ggml RMS_NORM then F32 MUL_MAT with PREC_DEFAULT. The qualified backend component marks norm OUTPUT to force fallback; the stager uses flagOFF. The same frozen backend source F32 branch calls cublasSgemm, with no BF16 conversion. No dispatch trace was collected here or retained for the component qualification, so exact emitted baseline GEMM symbol identity remains unverified; dtype/source equivalence is not a trace identity claim.

OFF still fails its pre-existing serial/cohort state5 (layer1.raw_kv F16), after12 normal snapshots. ON fails the first OFF/ON residual gate. Neither reaches cancellation/restart; neither is ALLPASS. Thresholds remain NMSE1e-7 and maxabs1e-3×max(1,refmax). Better local FP64 accuracy does not automatically waive these gates. A separate predeclared downstream/model-quality qualification is needed before default enablement.

`causal-analysis.json` includes full-array errors and hashes of all saved operands. `bench/analyze_hc_f32_stager_causal.py` reproduces the analysis against the immutable local artifact (NumPy; use OPENBLAS_NUM_THREADS=1). Saved raw tensors remain outside git (~1.4GB). The private observation diff and full failure logs are retained here.
