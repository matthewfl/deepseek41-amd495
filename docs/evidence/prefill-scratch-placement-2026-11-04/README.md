# FFN scratch placement: no large difference

Model-free full bulk FFN, E384/D5120/H2304,8192rows, six routes, all compact
experts. Only explicit I8 operator scratch address changes between hipMalloc
and mlocked hipHostMallocNonCoherent. All weights/input/output addresses remain
device allocations. Capture disabled; warmups, alternating order, five repeats,
full output bitwise comparisons, allocation/readback outside timing. Batch gdb
exited normally. Shared GPU flock excluded other GPU/heavy build work.

| Routing distribution | Device scratch ms | Pinned host scratch ms |
|---|---:|---:|
|Uniform384|242.256|243.616|
|Moderate skew|238.902|232.332|
|Half active|229.547|232.377|
|Two thirds active|258.526|259.935|

Scratch1,627,790,896bytes. All outputs bitwise identical. This test finds no
large scratch-placement penalty; it does not qualify model-serving TPS or
rule out differences from placing weights/other graph tensors elsewhere.
This synthetic all-compact roster is not the production mixed roster.
Retained source, driver, raw timings and immutable-library location make the
specific comparison reviewable. No production change follows from this result.
