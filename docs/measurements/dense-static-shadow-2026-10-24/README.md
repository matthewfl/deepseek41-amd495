# Persistent BF16 shadow: rejected

Five actual native MXFP8 matrices were decoded once into exact BF16 shadows and compared with the maintained BF16 MMVF path using unchanged F32 activation containers. Every selected weight was finite and survived BF16 conversion exactly. This differs from the earlier on-the-fly BF16 WMMA screen. No production dispatch changed.

BF16 was slower in all 40 paired conditions (five matrices × q2/q3 × arbitrary/QAT input × hot/cache-pressure). Cache-pressure median ratios were 1.59–2.90× native; hot ratios were 1.19–4.38×. Added retained shadow bytes are charged below in addition to the original MXFP8 weights. This path is rejected; there is no full-model speed claim.

QAT-input, cache-pressure median wall milliseconds (native / BF16):

| Matrix | Additional bytes | q2 | q3 |
| --- | ---: | ---: | ---: |
| down | 23592960 | 0.0916 / 0.1890 | 0.0929 / 0.2521 |
| gate | 23592960 | 0.1002 / 0.1610 | 0.0993 / 0.1685 |
| indexer | 10485760 | 0.0469 / 0.0955 | 0.0469 / 0.1356 |
| kv | 5242880 | 0.0258 / 0.0454 | 0.0256 / 0.0489 |
| qa | 13107200 | 0.0564 / 0.0956 | 0.0569 / 0.1007 |

The probe uses existing `ggml_ds41_dspark_fp8_qat`, matmul and SCALE operators. Arbitrary F32 input explicitly contains values not representable in BF16. QAT is applied once outside timing, identically to both matmuls. Each condition has three warmups and 24 samples per format in ABBA order. A 64 MiB SCALE input plus 64 MiB output precedes each measured cache-pressure invocation, outside its timer; this exceeds the reported 32 MiB GPU L3 but is not a guaranteed cache flush. Timings include synchronous graph submission/completion. They are isolated component measurements, not 40-layer traffic or power-controlled end-to-end results.

All output values were checked finite. Independent F64 dots sampled 32 evenly spaced rows per query, using CPU-native decoded weights and the actual F32 inputs. Both kernels passed NMSE <1e-10; this is sampled numerical validation, not bitwise equality or a full-output numerical oracle. Maximum observed sampled NMSE: 7.84789415568e-14.

## Reproduction

Maintained target: `ds41-dense-precision-probe`; invoke `MODEL.gguf TENSOR --static-shadow`. The legacy tool mode is unchanged. This run compiled only the two tool TUs and linked existing root libraries read-only; the exact compiler/link arguments are in the artifact build-provenance.json, with the overlay build script saved alongside. No full target model was loaded: GGUF headers plus the selected bounded tensor payload only.

Artifact directory: `/home/llm-server/.cache/ds41-runs/dense-static-shadow-v1`. Raw JSONL copies accompany this report. The source model was `state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-iq2-iq2-q2k-native-row264-v1/model.gguf`.

```sh
flock /home/llm-server/.cache/ds41-gpu.lock timeout 60 \
  build/server/ds41-dense-precision-probe MODEL.gguf blk.0.attn_kv.weight --static-shadow
```

Repeat for `blk.14.indexer.attn_q_b.weight`, `blk.0.attn_q_a.weight`, `blk.0.ffn_gate_shexp.weight`, and `blk.0.ffn_down_shexp.weight`. The probe rejects matrices above 12,582,912 elements and K not divisible by 256. CPU conversion and combined upload times are recorded separately from steady-state timing.
