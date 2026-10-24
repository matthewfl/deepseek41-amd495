# Existing paged-attention paths: bounded source audit

No new existing-kernel dispatch supports a credible 2–4 ms saving against the fresh 7.7–7.9 ms/round attention family. This is a source/archived-evidence assessment, not another GPU measurement. Reviewed root source was e343872; the fresh diagnostic trace is `~/.cache/ds41-runs/decode17-b2-cache4-early-decode-profile-v1`.

## Actual topology and reuse

The relevant target has **64 attention heads**, latent dimension 512, raw window 128 and up to 512 selected compressed rows. Do not confuse 64 heads with the hardware wave width 32, or the 16 heads evaluated by one WMMA head group. In `runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu`, `ds4_flash_attn_d512_streaming_wmma_kernel` stages 16 latent rows ×512 elements, then reuses the staged tile for QK and PV. Query heads form the matrix rows. Q/K and softmax probabilities retain the existing F16 boundary; accumulation/output and split-state merge remain F32.

The current headgroup1/waves16/split5 path dispatches `(q,64/16,5)` CTAs, each with `(32,16)` threads: q3 gives 60 partial CTAs, followed by a per-head merge. Splits partition complete 16-key stages; they do not each reread the entire row set. `ds4_launch_indexed_rows_topk` constructs the indexed rows once per query before the head/partition kernel. Physical row lookup and mask loads are small compared with latent value loads.

Queries are already batched in one launch through `blockIdx.x`; that does not imply identical selected rows or causal visibility. Reusing latent tiles across different queries would require a new union/ownership schedule while retaining each query’s row order and mask. There is no existing flag that enables such sharing. A cached selection cannot be reused blindly across target layers: selection-source reuse already exists in graph construction, while each layer has its own latent values and cache mappings.

## Previously measured choices

- [Head groups and wave scheduling](paged-attention-scheduling.md): groups1/2/4 preserve per-head arithmetic. q3 median event times were .2782/.3357/.4981 ms; extra K/V reuse through larger head groups lost to their resource/scheduling costs. Waves8 changed reduction association and was about 54% slower at groups1.
- [Split KV](paged-attention-split-kv.md): split5 was the material improvement already adopted. q3 warm complete-graph means were unsplit .30601, split4 .16022, split5 .15913 ms. Split4 is effectively tied, not a new large opportunity.
- [Folded LDS](paged-attention-folded-lds-screen.md): reducing LDS 33600→25408 bytes doubled measured CTA residency 1→2, but q3 split5 changed .14211→.14270 ms. Folded split10 regressed further; original split10 also regressed q2/q3. The resource improvement was real and insufficient.

These archived figures are model-free warm graph timings, often including assembly, host gaps and merge. They are not additive with the fresh full-model kernel family, and they do not establish whole-model TPS. Numerical checks and their independent-oracle limitations are documented in each source report.

## Byte-traffic ceiling, with explicit assumptions

Assume q3, all 128 raw plus 512 compressed rows visible, 64 heads, headgroup1 and no cross-CTA cache reuse. A full round of value staging per layer is approximately

`4 head groups ×3 queries ×640 rows ×512 values ×2 bytes =7,864,320 bytes (7.5 MiB)`.

This treats all values as F16 for the estimate. Actual raw storage is F32 and rounds to F16 inside the loader, adding at most another 1.5 MiB/layer for the 128 raw rows. Physical cache reuse can lower external traffic; transient union lengths and masks can reduce or slightly change row counts. Split padding adds limited work to complete 16-row stages. This is an explanatory upper traffic model, not a hardware-counter measurement.

Row IDs under the same assumptions are only `4×3×640×4 =30,720 bytes/layer`, less than 0.4% of the latent-value estimate. Eliminating those reloads cannot explain a multi-millisecond opportunity. At the separately measured dense bandwidth reference 226 GB/s, all 7.5 MiB/layer over 40 layers represents about 1.39 ms of streaming time. Removing three of four head-group rereads would save at most about 1.04 ms in that idealized model, before added synchronization or reduced parallelism. This is not a hard runtime lower bound: attention has random loads, WMMA, softmax, barriers and a merge, and the actual bandwidth can differ substantially. It does show why counting map lookups or duplicated K/V bytes alone does not justify a 2–4 ms claim.

No new kernel, setting, or GPU test is recommended from this audit. The separately qualified F16 mask-assembly simplification removes an actual conversion round trip; it is not a new attention arithmetic schedule.
