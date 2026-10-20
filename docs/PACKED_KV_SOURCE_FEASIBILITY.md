# Packed KV: source audit and savings budget, 2026-10-20

Packed official KV formats offer a substantial byte reduction, but they are not
currently an exact storage-only change to Lucebox. Its attention KV does not
implement the downloaded official model's activation quantization. No code,
defaults, precision policy or runtime allocation changed in this audit.

## Official numerical values versus physical storage

Audited downloaded1017 reference revision recorded by the project:
`1bae0e1088993b9b82de08f59de5be5a34e42170`.
Local source: `~/llm-lab/models/DeepSeek-V4.1-Flash-1017/inference/`.

* `model.py` SHA256 `e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d`.
* `kernel.py` SHA256 `1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455`.

| Role | Official numerical quantization | Reference physical buffer | Candidate packed row, D512 |
|---|---|---|---:|
| Raw post-RoPE KV | E4M3 FP8, group32, power-of-two E8M0 scale | BF16 | 512 value bytes +16 scales =528 bytes |
| Compressed post-RoPE KV | E2M1 FP4, group16, E4M3 scale | BF16 | 256 value bytes +32 scales =288 bytes |
| Current Lucebox raw/compressed KV | F32 calculations rounded to F16 transport/cache; attention QAT absent | F16 | 1,024 bytes |

`generate.py:118` sets BF16 default. `model.py:664–680` creates ordinary cache
buffers under that dtype, but `_window_kv` at701–708 applies FP8 quantize/dequantize
**after RoPE**, over the complete512-vector including its rotated tail.
`_compress_kv` at740–762 applies FP4 quantize/dequantize **after compressed RoPE**,
with group16/E4M3 scales. Thus BF16 allocation does not imply unquantized values.
The old design notes about BF16 physical buffers need this distinction.

Raw scale semantics are in `kernel.py:23–38,41–90`: minimum amax1e-4,
`2**ceil(log2(amax/448))`, E4M3 round/clamp, dequantize back to BF16.
Compressed semantics at128–177: minimum amax `6*2**-9`, scale is
E4M3-rounded `amax/6`, E2M1 rounding after clamping to[-6,6], then BF16 output.
Preserve input BF16 rounding and scale floors/ties; a generic cast is insufficient.

## What is already reusable, and what is missing

Lucebox source base `de5382c`:

* `deepseek4_graph.cpp:2324–2343` only rotates projected raw KV;2709–2722
  writes plain F16 ring rows. No raw attention FP8 QAT is inserted there.
* Attention compressor call at2729–2779 explicitly passes `indexer_qat=false`.
  Its post-RoPE path at1554–1564 casts/stores F16. The existing128-dimensional
  `DS4_INDEXER_QAT` is a different group32/indexer contract and cannot simply be
  enabled for512-dimensional compressed attention KV.
* `fattn.cu:3129–3142` admits only F16/F32 KV for the DS4 specialized path.
  WMMA at2198 reads F16 staged rows. It has no packed-attention load decoder.
* `ggml-common.h:231–236` already defines MXFP8: E4M3 values with one E8M0
  scale per32. `dequantize.cuh:90–104` has its GPU value/scale decoder.
* `ggml-common.h:243–249` defines NVFP4: E2M1 nibbles with E4M3 scales per16.
  `convert.cu:742–778` has a GPU decoder. Its nibble order stores dimensionj
  andj+8 in a byte, rather than necessarily the official native packed order;
  a packer must explicitly target this layout.
* CPU quantizers exist at `ggml-quants.c:381,668`. They are not a suitable
  inference-thread GPU KV writer. Raw MXFP8's zero-group floor and compressed
  NVFP4's zero/minimum scale behavior differ from the official quantizers.
* Earlier runtime `src/hip/native_kernels.cuh:37` already implements tested
  BF16-input group32 FP8 activation quantization with the official amax floor
  and power-of-two scale. Its byte/scale output layout needs adaptation, but
  its quantization math is a useful existing building block.

Official compressed E2M1 times E4M3-scale values fit both BF16 precision and F16
range: the minimum nonzero scale is2^-9 and maximum finite scale448, so the
largest magnitude is2688. An exactly matching pack/decode can therefore feed
the current F16 WMMA stage without further compressed-value rounding. Raw FP8
times E8M0 can have a much wider exponent range; retain checks/fallback for F16
underflow/overflow rather than asserting exactness for arbitrary raw values.
None of this proves equality to the **current** unquantized attention values.

## Byte and time budget

For steady full640-row attention (128 raw +512 compressed), two32-head CTAs per
query and8,192 queries:

| Staged global payload, counted once per CTA | Bytes | Decimal GB |
|---|---:|---:|
| Current F16 | 10,737,418,240 | 10.737 |
| Raw MXFP8 + compressed NVFP4 | 3,523,215,360 | 3.523 |
| Reduction | 7,214,202,880 | 7.214 |

This is a3.05x payload reduction,67.1875% fewer bytes. It is a logical payload
estimate, not measured DRAM traffic: cache reuse, wave mirroring, memory transaction
granularity, early contexts and shorter layer/query bands all matter. At the
143.33ms synthetic baseline it corresponds to74.9GB/s logical payload/time;
that does **not** establish bandwidth saturation.

The previously measured streaming copy calibration was about242GB/s counting
read+write bytes; store was240.5GB/s. Neither is an attention read-bandwidth
measurement. If240GB/s were used only as an illustrative byte-transfer rate,
the7.214GB reduction would save30.1ms per full component. Do not claim that as
an attainable or limiting saving: actual traffic/bottleneck counters for attention
were zero/unusable and the external byte-counter calibration had a factor-of-two
caveat (`DS41_64K_500_10.md:444–447`).

The actual64K trace totals25.874seconds attention. Even zero-cost decoding with
the same relative byte reduction saves10seconds only if at least57.5% of that
time scales with these bytes. Closing445.824→500TPS on65,553 prompt tokens needs
15.932seconds; attention alone would require at least91.6% byte-proportional time.
Packer/decoder overhead raises those requirements. Packed KV may help combined
with the independently investigated FFN wins, but cannot be assumed to close
the entire gap.

## Bounded later experiment, if needed

First implement/qualify the official raw/compressed QAT against independent
BF16-reference edge cases, including scale thresholds, ties, zeros and full RoPE
tails. Compare current versus official-semantic attention quality explicitly.
Then test a resident batch GPU packer plus decoder feeding the **existing**
16-key WMMA stage; preserve the score/softmax/output schedule. Measure the full
packer+attention operation, not decoder-only timing. Reuse MXFP8/NVFP4 formats and
native activation quantization math, with explicit layout adapters and validity
checks. A segmented, typed raw/compressed/preserved-tail operand contract avoids
pretending mixed codecs form one ordinary F16 concatenated tensor.

Only a meaningful component win and numerical qualification would justify cache
writer/prefill/decode/snapshot integration. No prototype was started in this audit.
