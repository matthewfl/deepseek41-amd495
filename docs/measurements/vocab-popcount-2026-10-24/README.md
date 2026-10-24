# Binary vocabulary popcount bitplanes: rejected

The existing one_bit* experiment under `llm-lab/experiments/hnsw-vocab/multibit` uses sudot4 with unsigned sign bytes; no prior popcount variant was found in those sources/docs. This standalone screen tests a distinct exact implementation, without production integration or model loads.

The current production q1 dot scan and q2/q3 batched dot scan are copied as controls. Random synthetic sign weights retain the identical 129280×160 U32 format (82,739,200 bytes) and identical 517120 F32 scale bytes. Candidate query preparation retains the same 256-thread absmax reduction, scale and RNE clamp. A warp ballot packs each signed INT8 bitplane. For each 32 signs, the candidate computes selectedSum as the sum of popcounts shifted by bits 0–6 minus the bit 7 popcount shifted by 7, then uses the unchanged score expression `(2*selectedSum−qsum)*row_scale*qscale`. INT32 totals are bounded and exactly represented in F32.

All 129280 scores per query, every quantized query byte, both scale/qsum values are bit-identical to the production controls for q1/q2/q3 across random, all-zero and half-tie rounding input cohorts. This proves this finite synthetic screen, not arbitrary nonfinite-input behavior or language quality. No candidate selection/rerank change is proposed.

Quantization plus full-scan median event times, 31 samples/mode with rotating order:

| q | Hot dot | Hot popcount | Pressure dot | Pressure popcount |
| --- | ---: | ---: | ---: | ---: |
|1|.515201|.521845|.658360|.663240|
|2|.683720|.725801|.735280|.756841|
|3|.878441|.935641|.868041|.910281|

Units are ms. Cache pressure is an existing-style 128 MiB streaming kernel before each timed interval, excluded from its timer; it is not a guaranteed cache flush or a 40-layer model simulation. Warmup 3 and 31 rotated samples are bounded; no extra scheduling sweep followed. Candidate is slower in every measured case, including current batched q2/q3 control. Reject integration; a full model or full shortlist/rerank timing is unwarranted.

Reproduce the attached source with the command in provenance.json and run under the shared GPU flock. Build and execution both held that lock; terminal exit 0. Raw artifacts are `/home/llm-server/.cache/ds41-runs/vocab-popcount-v1`. Hashes were recorded after terminal completion, with source unchanged since compilation.
