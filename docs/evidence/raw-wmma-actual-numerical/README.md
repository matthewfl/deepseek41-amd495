# Numerical-only actual WMMA accumulation diagnosis

ONE numerical-only GDB run returned0/normalexit. No warmup, ABBA, throughput comparison, tolerance relaxation or production changes. Mapping launch plus one operand_ring launch; complete device .text equals the prior frozen kernel SHA31901c9b7457d906a48ddc625675276b636218f2344e85af88be1910383cba05.207VGPR/zero private/55296dynamicLDS, same80×256threads/512groups/32768WMMA perwave. All17resolved DSOs hashed beforeandafter; prior failedrun artifact unchanged.

Full2,621,440F32output words (10,485,760bytes), full oldCPUreference ofsame size,1024mappingwords and4096Bactualpayload retained. Repository has lossless gzip copies of both fullarrays; analysis.json hashes refer to decompressed arrays. All640waves produce identical4096word results, all finite. OldCPUreference independently reconstructed offline bitmatches the dump; GPUvsold reproduces the previousfailure exactly. Acc0 is now separately observable.

Independent mathematical reference: decodeBF16 bits to exact binary values; every product exactly representable as normalF32; calculate each16term dot and final512×sum(fourpairdots)+initialacc inFP64, then confirm each dot and finalsum exactly against Python rational arithmetic. No FP64rounding ambiguity remains for this payload. Allselected input/weight provenance remains qualified baseline GGUF plus capturedinput, not authenticated liveweight replay.

| Comparison | All maxabs | All NMSE | Acc0 maxabs | Acc0 NMSE |
|---|---:|---:|---:|---:|
| GPU vs exact mathematical |.00833130|1.071763e-8|.00625038|6.780345e-9|
| GPU vs old dotroundedF32 |.00812531|1.061533e-8|.00641632|6.718001e-9|
| GPU vs sequential F32fmaf |.00934982|1.233052e-8|.00562668|6.916254e-9|
| Old dotrounded vs exact |.00114608|1.174429e-10|.00074363|6.813894e-11|
| Sequential F32fmaf vs exact |.00618553|1.475243e-9|.00386238|8.168565e-10|

Old reference rounds a wholeFP64dot toF32, then adds it to theF32accumulator once perWMMA. Alternative CPU model uses ascendingk0..15 scalarF32fmaf for each original rotatedpair `(acc+r)%4`, repeated512times. Since each product is exactnormalF32, F32addition ofthatproduct equals scalarRNEfmaf for these data. This is an independent diagnostic accumulation order, NOT an asserted hardware order. It also exceeds the old1e-10NMSE cutoff versus mathematicalsum, even without GPU execution. Therefore the oldcutoff is not a general order-independent F32accuracy guarantee. GPU matches neither particular order exactly. No unsupported hardware-order search was performed. [AMD builtin description](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/docs-1.0.0/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html) specifies BF16-input FP32 accumulation, but does not supply an exact internal reductionorder sufficient to choose either CPUmodel as bitwiseoracle.

Conditional standard forwarderror envelope: `gamma_n = n*u/(1-n*u)`, `u=2^-24`, `n=32768`, `gamma=.00195694716`; peroutput bound `gamma*(abs(initialacc)+512*sum_all4pairs_all16terms abs(A*B))`. Assumes atmost32768RNE F32accumulation roundings fromexactproducts, without under/overflow or lowerinternalprecision. This is NOT a hardware guarantee, proof ofexactoperationorder or a replacement empiricalNMSE cutoff. Sumabs ranges67.7178–170.735; absolute envelope .132520–.334119 (acc0max.304765). Every observed result is inside; maximum observederror/envelope .043805, acc0 .033737.

Conclusion: different accumulation grouping/rounding is causally plausible and the oldstrictreference was insufficiently justified for actualdata. Neither the particular scalarorder nor exact WMMA internal arithmetic is identified. The broadconditionalenvelope rules out a violation ofthat assumedstandard bound here; it does not byitself validate hardwareprecision or qualify further performance control. No numerical threshold was changed and no further GPU experiment followed. Singlelaunch eventtime is merely diagnostic, with no steady-performance interpretation.

Source/build bench/prepare_actual_raw_wmma_numeric.py and bench/raw_wmma_actual_numeric_host.inc. Authorized run used existing bench/run_sensor_integral_gate.py with the newpinnedplan; no extra devicecode. Offline: `python3 bench/analyze_actual_raw_wmma_numeric.py ~/.cache/ds41-runs/raw-wmma-actual-numerical-v1`. Rawartifacts remain there, including all uncompressed dumps/source/binary/HSACO.
