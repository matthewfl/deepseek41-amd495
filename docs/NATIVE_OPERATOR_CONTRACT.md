# Official operator precision contract

Source: DeepSeek V4.1 Flash 1017 revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, native `inference/model.py` and `inference/kernel.py`. These are operator requirements for the new runtime, not implemented GPU kernels yet.

## Storage and interface are distinct

The common hidden-state interface is BF16 where the reference uses BF16. Native FP4 and FP8 linear operators do not simply multiply those activations by fully dequantized weights: `linear()` calls the blockwise FP8 activation quantizer before both quantized-weight GEMMs. Skipping that step changes the reference arithmetic even if every stored weight byte is preserved.

The runtime must explicitly reproduce this activation quantization in its native-precision baseline. Different activation formats or direct BF16 multiplication are separate operator experiments, with numerical/quality comparisons and an explicit performance reason.

## Native activation quantization

The reference uses 32 activations per scale, FP8 E4M3 output and unsigned E8M0 power-of-two scales. It computes the block absolute maximum in F32, clamps the maximum to at least 1e-4, rounds the F32 maximum/448 scale upward to a power of two, divides inputs by that scale, clamps to the finite E4M3 range [-448,448], and rounds into FP8. Verify exact rounding, negative zero, subnormal and invalid-value handling against an independent implementation before using GPU kernels.

## Native FP4 weights

Weights contain two E2M1 values per byte along the input dimension: the low nibble is the even element and high nibble the following element. Magnitudes are 0,0.5,1,1.5,2,3,4,6 with a sign bit. Every output row has one E8M0 scale per 32 logical input weights. Packed source bytes and per-row scale bytes are retained by the catalog and expert reader.

The native expert GEMM multiplies quantized FP8 activations by the FP4 code values, forms F32 partial sums over 32 input weights, applies the corresponding activation/weight scales, accumulates in F32 and writes BF16 outputs. The reference CUDA/TileLang reduction order is not automatically reproduced by a BF16 GEMM over entirely dequantized matrices; compare its output instead of calling that substitution bit-exact.

## Native FP8 weights

Dense FP8 weights use E4M3 values and E8M0 scales per 32 by 32 block; activation scales are per row/per32 inputs. Engram tables have a different per-row/per32 scale layout and their reference decoder rounds fetched values into the appropriate activation representation. They must not inherit the dense 32 by 32 scale addressing.

## Expert nonlinearity and routing

The reference expert converts gate/up projection outputs to F32, clamps the up projection to [-10,10] and the gate projection above at10 for this checkpoint, applies SiLU(gate) times up, and applies the provided routing weight before casting back to the input dtype for the down projection. The down projection then performs its own activation quantization. Do not move the routing multiply after the down projection without checking that the intermediate activation quantization remains equivalent.

Router scores use F32 linear arithmetic; corrected scores select expert IDs, while uncorrected scores provide normalized routing weights. Preserve the configured sqrt-softplus scoring, top6 selection and route scale1.5. Adaptive caching must not change routing to favor resident experts.

## Validation order

1. Exhaustive packed-value and scale decoding plus rounding boundaries, using CPU references and PyTorch dtype casts where supported.
2. Full small activation/weight tensors and scale-layout tests, including nonuniform expert IDs and tail sizes.
3. Real selected official expert matrices and FP8 projections with sampled independent dot products and complete small outputs.
4. BF16/FP8/FP4 kernel timings at decode and prefill shapes, including conversion/staging costs.
5. Native full-model teacher comparison before claiming model fidelity or attributing all quality differences to expert quantization.

## Source fingerprints

- `model.py` SHA256 `e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d`
- `kernel.py` SHA256 `1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455`
- `convert.py` SHA256 `035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76`
