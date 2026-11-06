# Current fused64 attention traffic: offline source bounds

This closes the missing **fused subset** source-operand budget in the older completed497.182TPS trace. It does not supply physical DDR bandwidth or a traffic estimate for the remaining fallback attention. No build or GPU execution was needed.

The retained trace and source commit `bfbfe6421bc57c90a27349ad46dbfbac5ebad7ad` contain4540 calls each to Q pack, the fused consumer and inverse RoPE. Every call has2048 queries, totaling9,297,920 query rows per stage. Trace grids and workgroup sizes independently agree with the host launch formulas. The script clips to the same marker-derived interval as the completed profile, records trace/source hashes and asserts matched counts. The fallback family lasts13.472468s; assigning it old two-pass bytes would be unsupported.

| Stage | Duration s | Main operand read GB | Main operand write GB | Main read+write GB/s while this stage runs |
|---|---:|---:|---:|---:|
| F32 Q→F16 pack |15.034132|1218.697|609.348|121.59|
| Fused attention consumer |80.618443|1218.697–7312.182|1218.697|30.23–105.82|
| Output inverse RoPE |9.855862|152.337|152.337|30.91|
| Covered subtotal |105.508437|2589.731–8683.216|1980.383|43.32–101.07|
| Other attention |13.472468|Unknown|Unknown|Unknown|

GB is decimal10^9 bytes. These are **source-lane main-operand bytes**: count the bytes named by each executing lane's source loads/stores, before compiler folding, wave broadcasts, cache hits, transaction granularity or other memory-system effects. They are not measured VMEM instructions, unique tensors, counter requests, cache misses, calibrated SMU traffic or physical DDR. Main totals exclude metadata and RoPE coefficients, listed separately below. Bounds refer to this definition only.

## How the bound follows from the current kernel

Read the frozen `ggml-cuda/fattn-ds41-fused64.cuh`, especially `load_frag_bf16` near215, `kernel` near238, `fetch` near293 and `inverse_rope` near434. The host eligibility/launch is `fattn.cu` near3947. This fused path performs QK and PV from the same staged F16 latent KV row; it does **not** write global scores or probabilities. The unused conservative two-pass workspace allocation is not memory traffic.

For each query, Q packing reads64×512 F32 elements (131072 bytes) and writes65536 F16 bytes. The consumer's Q fragment reads duplicate each source element between the two half-waves, naming131072 bytes rather than65536 unique packed bytes. It writes64×512 F32 output elements (131072 bytes). This duplication may be served by coalescing/cache; it is not twice the required physical memory traffic.

The consumer computes `raw_count = clamp(raw_last-raw_first+1,0,128)` and `n_keys = raw_count + clamp(selected_count,0,512)`. Each key stages512 F16 elements once,1024 bytes/query/key, shared by all64 heads and reused for both QK and PV. It fetches a payload only if the raw or selected ID lies in `[0,nkv)`. Hence the unconditional source bound is zero through640 payload rows/query, totaling0–6093.485GB across the consumer calls. The lower bound intentionally does not invent an average valid window. A claim of all640 valid rows for every call is false at early causal prefixes; shorter raw windows, fewer selected rows and invalid IDs suppress those global loads.

The last16-key chunk still executes padded matrix work, but `ki < n_keys` prevents fetching padded payload. Thus `ceil(n_keys/16)*16` belongs to an issued-arithmetic bound, not the KV byte formula. Source dot work is likewise bounded by0–0.779966PF for this subset; actual useful pairs and issued padded pairs require the missing counts. This must not be substituted for the separately derived whole-model useful attention count.

Inverse RoPE touches only64 rotated dimensions per head:16384 F32 bytes read and16384 written per query. It does not read/write the full512-dimensional output a second time.

## Extra source operands, kept separate

- Forward-Q RoPE coefficients name up to152.337GB of additional reads; the forward-enable argument is absent from the kernel trace, so the safe interval is0–152.337GB. Coefficients are shared across heads, making their unique footprint much smaller.
- The observed inverse-RoPE launch reads152.337GB of coefficient operands in addition to its main output reads. Its fixed loop/body determines this count.
- Consumer selected-ID accesses name up to1218.697GB at source-lane multiplicity:64 packets per compressed key×four-byte ID, up to512 selected keys/query. The actual integrated source repeats the same ID across dimension packets; cache/broadcast and compiler details determine machine service. This maximum is not a count of distinct IDs.
- Consumer sinks name19.042GB and initial raw-bound/count expressions name57.126GB at per-lane source multiplicity. Their wave-uniform loads may compile to scalar/broadcast operations. Do not add these figures to a hardware bandwidth counter or imply that each occurrence goes to RAM.

The JSON keeps these optional/control operands outside the main table to prevent mixing fixed tensor movement with compiler- and control-dependent request populations. Even adding source occurrences does not account for instruction fetch or memory transaction amplification.

## Missing evidence and interpretation

The kernel trace records launch geometry and times, not `ulen`, raw bounds, selected IDs, `nkv` arguments or forward-RoPE flags. Existing final-selection snapshots cover particular historical windows, not every call in this profile; they cannot reconstruct this run's validity sum. An exact source payload total needs per-dispatch sums of valid raw and selected IDs while their owners are live, plus the corresponding call identity/positions. A compact diagnostic counter could retain only those sums rather than reading all KV, but no such instrumentation or new model run is authorized here.

The current[ATT receipt](../current-production-fused64-att/README.md) establishes the consumer's real dependencies and exact code identity. Old[attention/indexer counter measurements](../attention-index-stage-budget/README.md) concern the earlier two-pass path: they cannot fill this fused traffic row. No cache-hit or DDR ratio can be inferred by comparing their bytes to these source counts.

This budget makes a physical-memory roof claim harder, not easier. The covered main-operand source rate is at most101.07GB/s under the full-validity upper case, but operand delivery, repeated LDS/WMMA fragments, reductions and barriers still consume time. Low main-operand rate alone neither proves unused matrix issue capacity nor free overlap: prior concurrent kernels interfered despite low aggregate memory rates. Conversely, these bytes do not establish saturation of a DDR interface. A matched, calibrated memory-domain measurement would be needed for that conclusion.

Reproduce with CPU-only analysis:

```
python3 bench/analyze_fused64_traffic.py \
  --profile ~/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1 \
  --output docs/evidence/fused64-traffic-current/traffic.json
```
