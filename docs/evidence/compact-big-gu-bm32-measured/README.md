# Compact BIG GU BM32: genuine occupancy-resource reduction, no performance win

Oneprivate existingtemplatevariant, sourced43f6d7, session48769terminal0/gdbnormal;
GPUlockreleased. No newmath/quantization/codec/activation policy. BaselineBIGGU
BM128/BN128/WTM32/WTN64→BM32/BN128/WTM16/WTN32. OutputMtiles18→72 (4x),
LDS55,296→27,648B. DescriptorBN128/threshold65 andallnative/SMALL/down/combine/
workspacepaths unchanged. Sourcekernel NOTqualifiedforintegration; evidenceonly.

Activecandidate119logicalVGPR→120physicalallocated(24granule),0private/0spills,
WGPmode1/wave32,256threads.1536VGPR/SIMD permits12waves;128KiBLDS/WGP permits
4CTAs (32waves/WGP→8/SIMD50%wave-slot ceiling). Baseline55KiBLDS permits2CTAs
(4waves/SIMD25%). Thusthis properlycrossesoccupancythreshold, notK32spilledcase
oroldBN32testwhichincreasedcompactBM/LDS. Actualresidentwaves/counters werenot
measured; theoreticalhigheroccupancy isnotguaranteedhigherutilization.

Matched4096(4*1024), E384/D5120/H2304/R6,48authenticnative experts+336distinct
syntheticcompactpayloads. Three fullpipelinecapturedcases:

| Case | Native routes | Groupcounts | Baseline ms | BM32 ms | Baseline/BM32 |
|---|---:|---|---:|---:|---:|
|uniform384|3072/24576=12.5%|64|159.994324|163.519287|.9784|
|commonhot|8178/24576=33.2764%|28–172|213.522720|214.837234|.9939|
|mid272|4344/24576=17.6758%|88–92|161.509201|179.776642|.8984|

Mid272 is explicitlysynthetic near17.68%realnativefraction, NOTcapturedactual
routing. UniformBIGGU isguard-only/negativecontrol: count64usesunchangedSMALL.
Its2.2%driftshows smallsequentialtimingvariation; hotshowsnomaterialgain and
mid272slows~11.3%, largerthanthatnegativecontroldrift. Fiveeventrepeats,discard2,
median3, baselinefollowedbycandidate, frozenpairedlibs, no otherheavywork,
unchangedpowerpolicy/noclocktelemetry. Includesgrouping/edgeconvert/activation/
down/combine/packing/scatter. No isolatedGUcomponenttime isclaimed.

Every251,658,240 outputbytes crosslibraryexact, allsplit/packed/replayNMSE0,
maxerror0. Propervectoralignment retained: LDSstride144B andF32/BF16rowstrides
16Baligned; packedIQ2strides/readexpressionsunchanged. No scratch/allocationdelta.

RejectTHIScandidate. Higherresidency tradesagainst4xactivationglobalreads,
~2xLDSfragmentreads/WMMA andmoreCTAoverhead. Nocounterproofisolatescause; this
isnotproofalloccupancyoptimizationimpossible. RealBIGGU21.135s/75.9sroutedFFN
and~188sfullprefill limits even2xBIGalone to~5–6%fullwallsavings. No2xwholemodel
claim or furthergeometrysweep justified. Alltestsource/commands/resources/logs/
hashes retained; object/ISA/binaries machine-local. Rootfreefor2048configuration.
