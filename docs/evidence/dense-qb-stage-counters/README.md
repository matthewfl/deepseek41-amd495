# Representative Q_B request counters

The existing frozen model-free CK comparison binary completed normally with correctness checks intact. Only dispatch 1 is analyzed; later matches belong to other shapes and are not combined.

Geometry: M32768 × N2048 × K1280, BF16 inputs/output, F32 accumulation. The emitted kernel is SIA1/SUM0; the serving profile uses SIA3/SUM256. This is evidence about a representative geometry, **not a direct serving bandwidth measurement**.

- Counter-pass time: 6.654 ms.
- Read requests: 589.619 MB; write requests: 134.218 MB.
- Total request rate: 108.77 GB/s.
- Useful dots: 171.799 GFLOP, 25.82 TFLOP/s.
- One-pass operand reads: 89.129 MB; writes: 134.218 MB.
- MT128 logical tiled reads: 2684.355 MB. Measured requests are much lower, demonstrating that this logical estimate cannot be treated as DDR traffic.

The 32-byte event unit follows the existing independent store/stream calibration. Downstream request scope is not independently proven physical DDR. Compare to 245.314 GB/s streaming only as a reference: this pass is below that rate and does not establish saturation. It also does not prove memory is irrelevant; latency, cache delivery and instruction scheduling can constrain throughput below the bandwidth ceiling.

Next control: reproduce the serving call/algorithm and collect the same counters, then combine with its existing instruction trace. Do not replace the full-server dense traffic row with this fixture's rate.
