# rocBLAS ALL BF16-output exact-shape screen

Session16556 terminal0 under exclusive nonblocking GPU/build flock, no concurrent heavywork. Source7e98555+53e3681+3c4c41e; query evidence adjacent. No production code or power-policy changes. InstalledrocBLAS5.2.0.dabb6df2b98-dirty. Same BF16 inputs/output, F32 accumulation, TN, strided batch1 and256MiB user-workspace cap. All45 returned solutions passed exact-shape memory-query guard with0bytes requested; signed indices preserved.

| Shape M,N,K | default ms | selected ms | speedup |
|---|---:|---:|---:|
| outB5120,1024,8192 |4.288713|4.230054|1.014x|
| outB5120,2048,8192 |8.887856|8.863439|1.003x|
| shared gate ORup2304,4096,5120 |4.096672|4.063984|1.008x|
| shared gate ORup2304,8192,5120 |8.117752|8.606124|0.943x|

All45 eligible solutions/case completed warm median-three screening before20s/case cap. Top3 received >=600ms sustained reranking. Selected versus default then used alternating order, at least three approximately250ms windows and >=600ms total per variant. Raw logs retain short screen, sustained top3 medians/totals, and final paired medians/totals. Individual paired windows were not separately printed. Thus complete refers to these returned exact-shape solutions, not other layouts/precision/libraryversions. Last case demonstrates that ranking gains need warm paired confirmation.

All selected full outputs finite; full NMSE versus default0 to2.54e-8,64 FP64samples/case NMSE1.64e-6 to3.32e-6 including BF16 output rounding. Other solutions received API/runtime screening, not independent full numerical qualification. Deterministic BF16random weights/activations differ from quantized modelpayloads; no fullmodelquality claim. These GEMM-only measurements establish no material tuning gain and justify no production algorithm override. No additional knob sweep follows.
