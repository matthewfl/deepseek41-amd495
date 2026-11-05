# K32 interleaved IQ2 GU: measured rejection

Private source9161d7e; occupancy auditdc83040. Session36514 terminal0, gdbnormal,
sharedGPUlock released. One private MMB TU, five originalDS41 flags plus scoped
DS41_MMB_IQ2_K32_PIPELINE. Frozenbaseline/variantGGML libraries, same authentic
48native expertpayloads (336compact), E384/D5120/H2304/routes6, four2048 chunks
versus packed8192. Fiveeventrepeats, firsttwo discarded, medianremainingthree;
wholeHIPcapturedoperator includesgrouping/conversions/activation/down/combine.
No fullmodel, broadtuning, mainlibrary change, or production integration.

| Packed case | Baseline ms | Candidate ms | Baseline/candidate |
|---|---:|---:|---:|
|uniform128routes/expert|250.272995|486.548157|.5144|
|hot56–342routes/expert|353.774902|454.092804|.7791|
|disjoint_stream96|262.234894|533.184692|.4918|

Allthreecases split/packedbitexact, NMSE/maxerror0, captures/replays0NMSE.
Crosslibrary every503,316,480 outputbytes exact (hashreceipt included).
Current source candidate modifies only BIG IQ2 GU; small/native/down unchanged.
Theunchanged small-splituniform timing508.8→500.0ms is a usefulnegativecontrol,
whereas disjointsplit usesBIGgroups and slows251.8→532.0ms.

Resourceobservation: candidate256VGPR,61,440B LDS,344privatebytes,
181VGPRspills versusretainedbaseline253VGPR/55,296LDS/private0. Newspilltraffic
is consistent with substantialregression, but no componentcounterprofile
isolates its exact causal contribution. Both resourceLDSlimits permit2CTAs/WGP;
thiscandidate neverclaimedhigheroccupancy. Active ISA retained privately as
~/.cache/ds41-runs/compact-gu-k32/active-isa.txt confirmsBF16/F32WMMA.

Reject THISimplementation: numericalqualification succeeded but large slowdown.
Do not infer all futurecodec/WMMApipelines impossible, or silentlyretune/register
strip/refactor beyondtheauthorizedonecandidate. Existingcompileralreadyvectorizes
decodedLDSwrites; no duplicatefullcodec-perquery issue was found. Nopromised2xgain.
