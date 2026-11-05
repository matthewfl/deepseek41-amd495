# Matched production compactVMM versusmalloc, packed4096

Actualproduction VmmExpertArena(group2,segmentedtrue), unchangedcurrentGGML
kernel/library, E384,D5120,H2304,R6, four1024rowstreams. Eachprocesskeeps BOTH
3,822,059,520B physicalpayloadsets resident (total7,644,119,040B), source malloc
payloads unique perexpert, byte-identicalD2Dcopies into VMM. Not zero/compressed/
deduplicated, not claimedactualGGUFcompactbytes. Onlycompactpointertablechanges;
48authenticnativepayloads remainhipMallocinbothmixedmodes, separatefromproduction
nativeNonCoherenthoststorage. Sameinputs/rosters/sharedcombine/scratch/kernel.

| Nativeexperts | Packedcase | malloc ms | VMM ms | malloc/VMM |
|---:|---|---:|---:|---:|
|0|uniform|144.910431|148.554031|.9755|
|0|hot|174.865280|190.674194|.9171|
|0|disjoint|157.653717|153.295044|1.0284|
|48|uniform|167.407745|173.885117|.9627|
|48|hot|224.510590|213.663879|1.0508|
|48|disjoint|168.645874|178.336075|.9457|

WholeHIPcapturedpipeline:5eventrepeats,discard2,median3; mallocfollowedbyVMM,
allcompactthenmixed. NooverlappingheavyCPU/GPUwork, unchangedpowerpolicy,
noclocktelemetry. Observedsmallroster-dependent±~8%changes do notexplain1.5–2x
actualmodel/microgap. Not a statisticalequivalenceproof or universalallocatorcap.
Initial4096case answersactual1024×4prefixgeometry;8192notrun inthiswindow.

All12scenarioexecutions normalgdb, split/packedbitexact andcapture/replayexact.
Full251,658,240B outputs malloc/VMM bitwiseequalforeachnativecount, hashesrecorded.
Pointerqueries bothdevicememorytype2/device0/managed0/flags0/nohostalias.
VMMminimumallocationgranularity4096;192groups×3handles, GUgroup6,082,560B,
downgroup7,741,440B, noaddedtailguards. Sourcecreationpinned/locationDevice/
zeroallocflags recordedassource-requested, NOTindependentlyqueriedproperties.
Minimumgranularity DOESNOTestablishphysicalPTE/hugepage/cachepolicy.

Initialsession11902 completedmallocnumericsbutabortedHIPteardownafteroptional
hipMemRetainAllocationHandle→query→Release (absentfromproduction). Removing
ONLYthatobservationalownershipmutation, rerunsession3049allfourprocessesnormal.
Initialtimingsdiscarded; failurelogretained. Thisisfixturefix, notproduction
VMMruntimefix; no proofwhichHIPinternalownershippathcausedtheabort.

Frozenlibraries/privatefixtureonly. No fullmodel, allocatorchange, orproduction
integration. Session3049terminal0/GPUlockreleased. Nativeallocationpolicy and
realroutehistogram/paddingremainseparatepossiblemodel/microdifferences.
