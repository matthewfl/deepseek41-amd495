# Conditional actual versus dyadic raw-WMMA diagnostic

ONE bounded comparison returned0/GDBnormalexit; originalfailedCPUoracle and numerical-onlyartifacts remain immutable. Identical GPU .text SHA31901c9b7457d906a48ddc625675276b636218f2344e85af88be1910383cba05; unchanged207VGPR/55296LDS/private0, original WMMAopcode/lane_stride32/16accumulators/80×256threads/512groups/32768WMMA perwave. Actual anddyadic4096Bpayloads, retained10MiBnumerical-onlyGPUreference and17DSOs hashed beforeandafter. Productionunchanged.

Arithmetic qualification remains FALSE. OriginalCPUdotroundedrecurrence formula and cutoff1e-10 are still computed/printed, still fail actualall NMSE1.061533e-8 andacc0 6.718001e-9. Continuation is authorized solely for this diagnostic on full2,621,440word BITWISE repeatability against retainedGPUoutput beforeandafter every actualwindow (includingwarmup). Fiveactualwindows, tenfull checks allpass, plusmapping/finite/immutability. Repeatability is not arithmeticcorrectness or modelquality. DyadicoriginalCPUgatespass. No tolerance was changed.

Predeclared3sdyadic+3sactualwarmups, then ABBA0,1,1,0 twice with≥1s eventtime eachwindow. Events exclude CPUreference/repeatabilitycopies; unchanged kernelinit/barriers/epilogue remain charged eachlaunch. Rawtimedwindows(ms):4.64387018,5.09055425,4.99812411,4.70261032,4.61009025,4.97843467,4.99806236,4.52764719.

| Mode | Median ms | Rate atmedian TF/s | Runtime range ms |
|---|---:|---:|---:|
| Dyadic varied |4.626980215|37.12977|4.52765–4.70261|
| Actual baselinegate+capturedinput |4.998093235|34.37285|4.97843–5.09055|

Actualmedian runtime is1.080206×dyadic (+8.02%); rateabout.92575×. SeparateABBAround ratios1.079409/1.091791. Dyadicfirst→last runtime falls2.50%; actualfirst→last1.82%; reportdrift ratherthanonepointforecast. Bothroundsretain direction.

290full264Bmetrics samples retained at50ms with host-observed stdouttimestamps. Timedwindow means rawfiltered GFXclock dyadic1910.45/actual1886.50MHz; socket53.834/53.861W; GFX11.587/11.502W. Sensor1sfilter, changingoperandhistory, approximatehost windowboundaries andpower attribution limit interpretation. Values differ in magnitudes/exponents/zeros/mantissas/accumulatortrajectory, so this does NOT isolate entropy or establish energy/DVFScausality.

One deterministic actualtile's value-dependent rawWMMAcost isobserved with exactlythe same instructionstream; dyadic rawreference isabout8%optimistic inruntime for this conditionalcomparison. This is not a physicalroof or universalactualoperand rate, and does not byitself explain canonicalmixedinstruction loss. Provenance is baselinepreparedGGUFweights withcapturedinput/routes, not authenticatedliveweights. No serving/TPSclaim, no additionalexperiment.

Artifact ~/.cache/ds41-runs/raw-wmma-actual-repeatability-v1 contains exactsource/binary/HSACO/.text/reference/payloads. bench/prepare_actual_raw_wmma_repeatability.py onlychanges hostcontrol; bench/run_actual_raw_wmma_repeatability.py pins inputs+DSOs andcapturesGDB/telemetry; bench/analyze_actual_raw_wmma_repeatability.py reproduceswindow/drift analysis offline. Existingpayload/referencebytes are in ../raw-wmma-actual-operands and ../raw-wmma-actual-numerical, with hashes here.
