# Why one faster matrix kernel is insufficient for 1000 TPS

This is conditional arithmetic from the single detailed four128K trace, not a new performance measurement. Its524288 tokens took1054.520s. Counted useful matrix dots total approximately9.655PFLOP; other GPU operations182.974s and time outside the GPU union47.334s sum230.308s. Codec, reduction, softmax, address/control and other work embedded in matrix-containing phases is not included in the dot count.

If every counted dot could run at the same effective rate and all embedded overhead vanished, keeping that230.308s unchanged gives:

|Hypothetical useful dot rate|Dot time|Dot time + other work|Aggregate TPS|Additional saving needed for1000TPS|
|---|---:|---:|---:|---:|
|15TFLOP/s|643.667s|873.975s|599.9|349.687s|
|20TFLOP/s|482.750s|713.058s|735.3|188.770s|
|25TFLOP/s|386.200s|616.508s|850.4|92.220s|
|30TFLOP/s|321.833s|552.141s|949.6|27.853s|
|34.37TFLOP/s|280.914s|511.222s|1025.6|0s|

The34.37 rate comes from a separate raw-WMMA operand-ring diagnostic. It is not a sustained production ceiling: clocks, operand mix, instruction delivery and precision differ. The table must not be presented as a hardware roofline proof. In particular, mixed true-F32/BF16 work cannot automatically achieve one BF16 matrix rate. No row establishes attainability.

The arithmetic nevertheless exposes a budgeting problem: even an optimistic25TFLOP/s average over all useful dots still needs92s removed from other work, before paying any remaining codec/softmax/operand overhead. A fastest isolated GEMM or an instruction-count reduction cannot by itself establish1000TPS. Conversely, improving only copies and launch gaps cannot supply the396s required by the latest lightweight run.

Next measurements should resolve resource constraints, not repeat closed controls. The exact current GU capture localizes repeated stage frontiers but does not independently assign their delay to DDR, fences or decoder work. Removing canonical global fence obligations was measured and gave no material gain. Dense Q_B already has calibrated request counters, but their cache/request domain is not physical DDR. A bounded filtered-read integral for that exact operation is the next selected experiment to distinguish gross external-read pressure from internal operand delivery. It must retain output/immutability checks and report read-only sensor scope, background uncertainty and its model-free workload context.

This analysis does not rescale older traced phases onto the latest569.632TPS run. It identifies coupled targets: matrix-containing stages need substantially higher effective throughput, and non-dot/materialization work also needs a material reduction. The1000TPS goal remains unverified.
