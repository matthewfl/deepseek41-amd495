# Signed-F16 IQ2 LUT: exact numerical pass, performance rejection

Private source8aac3a7, macroOFF inmain. Session26122 terminal0; gdbnormal,
nonblocking sharedGPUlock released. OneprivateMMBTU, fiveexistingqualifiedflags
plus DS41_MMB_IQ2_SIGNED_GRID. No mainlibrary/runtime changes or tuning sweep.
Source remains privateexperiment; this evidencecommit independentlycherry-pickable.

Exhaustive actualGPU fixture:32,768grid/signcodes x22finiteF16scalebits x16scale
nibbles x8values =92,274,688 comparisons, zero bitdifferences inclsignedzeros,
negative/subnormal/maxscales. Wholeoperator E384,D5120,H2304,R6,48authenticnative
+336compact: allthree split/packed/capture/replayexact, full503,316,480 bytes
crosslibrarybitwise identical. No modelquality extrapolation needed or claimed.

| Packed8192 case | Baseline ms | LUT ms | Baseline/LUT |
|---|---:|---:|---:|
|uniform128routes/expert|242.433746|255.992676|.9470|
|commonhot56–342routes/expert|330.470795|368.571625|.8966|
|disjoint96experts/stream|251.650833|277.229065|.9077|

Existing maintainedwholepipelineHIPcapture timing:5eventrepeats,discard2,
median3; grouping/conversions/GLU/down/combine included. Baseline followedbyLUT,
sameinputs/weights, unchanged power policy, noclocktelemetry, no overlapping
heavyCPU/GPUjob. Rejectmeasuredcandidate: no demonstratedwin or needforrerun.

Activekernel253VGPR/55,296B LDS/private0/spill0, samebaselinebound. Readonly ELF
symbol mmb_iq2_signed_f16 size0x80000 confirms524,288deviceglobalbytes.
Nofirstcallallocation/initkernel, but staticallocation isrealphysicalmemory.
Futureintegrationwouldneedexplicitdevice/platformallowance+hostmoduleoverheads;
nointegration/admissionchange made. Actualexperts/weightpayloadunmodified.

ISA verifies proposed instructionelimination: retainedbaseline fullGUfunction
cndmask200→72,and_b1696→0,cmp_eq_u1648→0; globalLUTloads16grid64+16signbyte→
16signed128, F16→F32converts16→80. These areSTATIC wholefunctioncounts including
prologue/tails, notdynamicinstructionrates or currentcalibratedcountertotals.
Largerlookupfootprint~2KiB→512KiB andgreaterLUTbytes/otherconvertpatterns are
plausiblecosts, but nocountersisolatedcausality. VALUcountreduction alone does
notpredictthroughput. Correct calibratedGUuseful~17.9TF/s is not the earlier
~5TF/swholepipelineproxy; raw45TF/s cannotjustifyassuming9xcodecheadroom.
