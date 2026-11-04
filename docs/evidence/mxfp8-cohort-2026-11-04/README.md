# Twelve-column MXFP8 diagnostic

The fixture directly instantiates the production MXFP8 kernel with twelve
columns. Each full output matches twelve independent q1 evaluations bitwise.
It compares three q4 calls (variant0), one q12 call with four/two row warps
(variants1/2), and q8+q4 (variant3). Warm and 64 MiB cache-evicted measurements
alternate variants, discard four initial repetitions and report medians.

No production dispatch is changed. **Reject simply widening this kernel as a
speed improvement:** q_b and output_b are slower at twelve columns, despite
sharing each decoded weight across more inputs. Shared FFN is approximately
flat when warm and slower when cold. The small q_a warm gain does not justify
changing all dense products. A wider verifier still needs a measured dense
projection strategy; batching alone does not guarantee the throughput target.

| Shape | Three q4, warm | q12/four warps, warm | Three q4, cold | q12/four warps, cold |
| --- | ---: | ---: | ---: | ---: |
| q_a | 0.0728 ms | 0.0671 ms | 0.1257 ms | 0.1674 ms |
| q_b | 0.5978 ms | 0.9483 ms | 0.7324 ms | 0.8096 ms |
| output_b | 0.6486 ms | 0.8312 ms | 0.8080 ms | 0.8529 ms |
| shared_up | 0.1724 ms | 0.1727 ms | 0.2221 ms | 0.2722 ms |

Run with the optional GPU fixtures enabled:

```sh
cmake --build build/server --target ds41-gpu-mxfp8-cohort-columns --parallel 32
python3 tools/run_gpu_test.py "$PWD/build/server/ds41-gpu-mxfp8-cohort-columns"
```

This is a random-data component diagnostic, not model quality or serving TPS.
