# Independent weight-only asynchronous paired IQ2 GU: exact, slower

SourceoriginalHIP/C++ (no externalMojo source copied). Protocol first qualified asinteger-only in164507e2/a31fb330. Standalone mathresource84590 passed195logicalVGPR/0private. Matchedbuild42449 and GDB97616 terminal0 underexclusiveflock. No fullmodel, productionkernel or precision changes. Primary scope:256 independent128channel/K5120 G/U quantweighttiles (86,507,520B) and one shared cached128-row BF16activationowner(1,310,720B). Each tile has independent source-ID mapping. This is rawF32G/U, NOT fullFFN/serverTPS or uncachedDDR performance.

FixedNT384(4producer+8consumer),BM128/BN128/BK32,pitch40. Three weight-only G/U banks61440B+44B counters; no activationLDSbank. Qualified independent generation/arrival/retirement protocol with one initializationCTAbarrier; consumers load BF16 activation directlyglobal into WMMAregisters. CanonicalIQ2decoder, scale association, BF16weightRNE and ascending320K16 accumulations unchanged. Consumeraccumulators initialize only in theirbranch. All inactive tailwaves still retire. Every timed launch includescounter/entryinitialization. Workgroup-scope acquire/release is unrelaxed; emittedVMEMdrains/L0invalidations remain a measured implementation cost.

Matched resource metadata:

|kernel|logicalVGPR|physical24granuleclass|SGPR|LDSbytes|private/spills|
|---|---:|---:|---:|---:|---|
|canonicalK64rawreference|252|264|see receipt|55296|0|
|weight-onlyasync|191|192|54|61484|0|

CandidateISAhas16WMMA sites in retainedtwo-K16innerloop and160packetouterloops, realDSvectorweightaccess/counteratomics, rawF32accumulatorswritten globally, exactlyone`s_barrier`, noactualscratch. These are resource/algorithm gates, not proof ofobservedtwoCTAoccupancy or devicebusy. Originalcompile-only mathscope used shared IDs; matchedkernel adds eachCTA's`blockIdx*ncols` IDsegment to followtheactualcanonicalfixturecontract. No geometry/math change.

All8,388,608 G/U F32outputwords are bitexact forEACHN97/64/128 including zero untouchedtailwords. Independent64FP64spots/case NMSE4.6804e-11/4.8455e-11/6.2576e-11,maxabs<=1.068e-5. Allpersistentprotocolabortstatuswords remain0. Tails97/64qualify BEFOREN128timing. Ifanyabortoccurs, outputsareinvalid and noRESULTisaccepted. Statusbits persist acrosslaunches/windowchecks, so anearlierabortcannotbehiddenbyalaterlaunch.

Four alternating~150ms windows/arm give canonicalreference5.012624ms versusasync6.777661ms,0.73958x speedup (35.2%slower). Samefrozenbinary/weights/inputs/outputs and no concurrentheavywork. This rejects the current implementation as a speedup, but does not byitselfreject everyasynchronousweight-ringalgorithm. ParentrequestedONEpairedATT beforearchitecturalclosure to separatecounterglobalfences/directactivationVMEMdelivery/producerdecode. Trace11810terminal0 capturedsamev2binary; its analysis is separate.

v1 compiled but was NEVERrun: corrected perlaunchstatusclearing (couldhideearliertimedaborts) and oldhostcaseorder (timedN128beforetailoracles) in v2. The first metadata-parserattempt searchedLDSafter`.name` althoughfieldisbeforename; fullkernelblockparse confirmedactual61484B/private0/192class; no resourceviolation. Frozenv1 retained locally. These are harness/metadata corrections, not algorithm variants. Futureiteration should separatelyfreeze/exportthecanonicalbaselineobject and compilecandidate/hostobjectsindependently ratherthanrebuildunchangedMMBtemplates; no suchrefactorchangedthisresult.

Maintainedbuildsource: `bench/prepare_compact_gu_async_ring_control.py --build BUILD --output NEWDIR --build-now`; noGPUruninbuilder. Standalone resourceonlybuilder is `prepare_compact_gu_async_ring.py`. Fullcommands/hashes/logs retained. GDBmustrununderrootcoordinatedexclusiveflock andtimeout. No productionintegration or fenceloweringchange follows this negativecontrol.
