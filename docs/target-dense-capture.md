# Bounded target dense activation diagnostic

`LUCE_DS41_DENSE_CAPTURE_DIR=/absolute/new/directory` opts into an untimed diagnostic. The flag is cached at first dispatch; set it before starting the process. Disabled dispatch does no filesystem polling. Create the directory and an `arm` file **after startup/warmup and immediately before the desired target decode**. The flag disables executable replay even before arming. Do not use this process for headline timing.

The observer records the first eligible invocation of each `(layer, operator, q)` for layers 0, 20, 39 and q=1..5. It matches canonical target checkpoint weight names (following weight views), MXFP8 weights, F32 activations, and these exact geometries:

| Operator | Weight dimensions | Activation dimensions |
|---|---|---|
| Q_B | 1280 × 32768 | 1280 × q |
| O_A | 4096 × 1024 × 8 | 4096 × q × 8 |
| O_B | 8192 × 5120 | 8192 × q |

It copies the activation and current F32 output after ordinary operator execution, synchronizes that stream, then packs logical elements with ne0 fastest. Original strides/shapes are preserved in metadata; padding is excluded from payload. Each physical input/output span is limited to 2 MiB, at most 45 directories exist, and an existing directory prevents overwrite, including incomplete captures. Metadata is published last. The arm file (up to 64 KiB) is copied as provenance.json; put checkpoint SHA, request/prefix identity, source SHA, strict settings and position there. Weight payloads are deliberately omitted: resolve the exact checkpoint tensor using weight_name and verify checkpoint SHA before comparison. Canonical suffix matching excludes indexer and draft weights.

Existing route captures contain normalized FFN input5120, not Q_B input1280/O_B input8192. Draft reference captures contain target layer features and draft noise/taps, not these target operator boundaries. Existing `check_mxfp8_output.cpp` provides a synthetic decoded-weight double accumulation oracle and BF16 output rounding; `dspark_fp8_reference.py` independently validates official DSpark block32 UE8M0/E4M3FN activation quantization. Neither is an end-to-end target quality oracle.

For a BF16 WMMA candidate, compare these same captured inputs and exact checkpoint weights against (1) current native output, (2) decoded-weight F64 accumulation with the candidate's explicit BF16 input/output boundaries, and (3) official FP8 activation quantization plus BF16 output where the target checkpoint/operator actually specifies it. Report maxabs, relative L2/NMSE, and finite/nonfinite counts per operator/layer/query; synthetic extrema remain necessary. Then run target logits/top-token-margin comparisons and full target decode/rollback state tests. Local output closeness alone does not establish unchanged model quality; bitidentity to a stronger F32 baseline is not required by the official BF16/FP8 arithmetic.

Host-only transport regression (no HIP build or model):

```sh
g++ -std=c++17 -O0 tests/runtime/check_dense_capture_host.cpp -o /tmp/check_dense_capture_host
/tmp/check_dense_capture_host
```

Executed PASS: real observer header with a host transport double tests explicit arm, strided F32 packing, current output transport, no-overwrite, canonical indexer exclusion and q>5 rejection. Native compilation and actual GPU observer execution remain integration checks. The hook follows ordinary unfused MUL_MAT dispatch; if a future fusion consumes one of these operations, absence of its capture is explicit, and the diagnostic must be extended rather than inferring a match by shape.
