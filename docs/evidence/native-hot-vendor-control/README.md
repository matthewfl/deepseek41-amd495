# Matched native hot GU versus BF16-output hipBLASLt: no material gain

Session64378 terminal0 under exclusive shared GPU/build flock; one current MMB TU compilation, copied paired libraries, bounded GDB, no model/power/production changes. The five original MMB compiler flags and exact commands are in plan.json. This is one official cached layer0/expert0 payload with deterministic F32 input and varied route weights, not captured model activations or a fullFFN/server test. TestedQ2048/4096/8192 addresses the actual64K native-hot distribution, rather than assuming uniform128routes.

Precision/validation: all23,592,960 GPU-expanded BF16 G/U weight words equal independent CPU E2M1/E8M0 decode, including the canonical BF16 rounding. Native input is the SAME existing bulk F32→BF16→per32FP8-restored-BF16 edge. Baseline is actual current fused nativeGU BM64/BN128; vendor is BF16AB/CD/F32compute hipBLASLt, with the existing native BF16G/U edge, DS4 clamp, routing multiplication, BF16hidden and original per32FP8hidden conversion. Six saturated CPU activation vectors match BF16 bits. Baseline64FP64dot→BF16G/U→DS4routing→BF16hidden spots are exact for allQ. Vendor BF16 G/U FP64 spotNMSE2.62e-6..3.86e-6, as expected for BF16output. Full pre/post-FP8hidden finite and numerical gates pass; outputs are NOT bitexact. FullhiddenNMSE is a fixture sanity result, not model-quality approval.

|Q|native total ABBA ms|vendor total ABBA ms|native GU+hiddenFP8 stage ms|vendor GU+activation+hiddenFP8 stage ms|GPU expansion ms|gather ms|
|---|---|---|---|---|---|---|
|2048|7.462,7.274|7.840,7.672|6.702,6.472|6.019,6.029|.708–.749|.338–.354|
|4096|14.512,13.189|14.833,14.441|12.558,11.818|12.106,11.928|.692–.707|.657–.659|
|8192|28.499,26.841|28.051,28.045|25.055,24.244|23.861,22.952|.699–.712|1.332–1.338|

Each total includes original inputconversion and either fusednativeGU+hiddenquant, or fresh GPU expansion+gather+twoGEMMs+activation+hiddenquant. No persistent/predecoded cache assumption. Each reported window is median7 events after warmup; ABBA0/1/1/0. Secondary per-component medians are separately timed, so their sums need not equal total. Setup/allocations/route maps/descriptors/CPUoracles/heuristic selection excluded symmetrically. No full-down/combine costs are included. Clock drift is visible; this is not a precise small-regression claim.

|Q|preFP8hidden NMSE|postFP8hidden NMSE|postFP8 differing/words|maxabs postFP8|
|---|---:|---:|---|---:|
|2048|8.1704e-10|5.7800e-9|823/4718592|.0000610352|
|4096|7.5081e-10|1.3395e-8|1648/9437184|.0001220703|
|8192|8.3336e-10|1.5593e-8|3335/18874368|.0002441406|

Sixteen existing Lt heuristics returned per shape (bounded screen, NOT exhaustive vendor algorithm proof). The best pair was selected outside primary timing. Total simultaneous GPUowners974,209,337B, including47,185,920B expandedG/U,12,533,760B original code/scales, both-arm working/reference outputs and268,435,456B reserved vendor workspace. There is no model-sized mirror. This owner union is fixture allocation evidence, not serving workspace admission. Actual chosen algorithms may need less than reserved workspace; raw heuristic details retained.

Decision: reject this bounded integration candidate. AtQ2048/4096 all charged vendor cost is slower/overlapping current native; atQ8192 totals overlap (~28ms), far from a major gain. Excluding expansion/gather exposes only a modest stage benefit, not a supported fulloperation win. Actualnative9TF/s from a different full-stage scope must not be assumed for this one-expert current-packetized control; compare measured matched timings. No further vendor tuning/sweep, production change or fullmodel restart follows this receipt. All jobs terminal and GPUlock released.
