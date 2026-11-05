# ATT: packed-half scale dependency drains compressed prefetch

Source/retainedISA/actualATT only, no implementation orbuild. Primaryinput `~/.cache/ds41-runs/iq2-gu-att/stats_ui_output_agent_62323_dispatch_7.csv`, baselinekernel48. ItsVaddr matches retained baselineISA exactly, includingcode/scaleloadandWMMA PCs. This measured wait supersedes treating only postWMMAgridlookup as the nextoptimization target.

|PC|instruction|hits|stallaggregate|stall/hit|
|---|---|---:|---:|---:|
|519494|s_waitcnt vmcnt(0) lgkmcnt(0)|1264|1122821|888.31|
|5195c0|s_waitcnt vmcnt(0) lgkmcnt(0)|1264|1306159|1033.35|

TwoPCs total2,428,980 of9,959,551 listedStall units (~24.39%) in THIS sampledATT receipt. Do not callthis24%kernelwall or extrapolateabsoluteallwavecycles: sampled/tracedwavecoverage andoverlapmatter.

`mmb.cu` load_regs lines525–535 loads fourcooperativerows' nextcompressedcodeuint2 andhalfscales; sourcecalls itbeforecurrentWMMA. Compiler packs halfscale arrays acrossVGPRhalves. ISA519464/519478 loads64bitgate/upcodes;51946c `flat_load_d16_hi_b16 v193` writesupperhalf;519480 `flat_load_d16_b16 v194` writeslowerhalf. At519494 itwaitsALL VMEM/LGKM then519498 `v_mov_b16 v194.h,v193.l` packs/copiesa differentlogicalhalf. Thependingpartial-VGPRload andcrosshalfcopysharewholeVGPRscoreboardlifetime, requiringa completionfence beforethecopy. Similarpattern:519590/5195a4 codes,519598 upperhalfscalev195,5195ac lowerhalfv196,5195c0 waitall,5195c4 copiesv195.l→v196.h. Bothfences occurwithin nextpacketload_regs, BEFOREcurrentWMMA519800..5199bc. This is not merelytheintended consumerwaitaftertheWMMAoverlapwindow. Sourceprefetchintentthereforedoesnotproveoverlap incompiledcode.

The ATT directlyestablisheslarge waits atthesePCs. Identifyinghalfrepacking as the avoidabletrigger follows source/ISAdependency, but cannotassignallVMEMlatency toscale loads: vmcnt0 also drainscode/activationrequests. Emittedinstructionclassification doesnotmeasurephysicalmemorylatencybyitself.

One bounded fix/control: retain each loadedF16bitpattern inrawuint32 nextpacketstorage, nohalf-typedpayload/livehalfpackinguntilstore_lds AFTERcurrentWMMA; reconstructlow16asoriginalhalfonlyatitsrealconsumer. Originalmatrixdata, exactscalevalue, BF16rounding, LDSbytes, barriers, geometry, descriptorsandKorderunchanged. Preferzeroextendedu16loadtoraw32; ifthecompilerre-packsafterSROA, one explicitVGPRoperandbarrier onrawvalue canforcewordlifetime, withthatcostreported. A4bytewordloadincludingadjacentunusedpayload isanotherimplementationoptionbutchangesreadsizeandmustnotbeconflatedsilently.

Nominalscaleinventory growsfourpacked32bitwords→eightwords (+4VGPR), so<=253VGPR/no-spill isNOTguaranteed. Firstsourcechange shouldbe raw32alonewithtightaddress/index temporaryscope, notan unrelatedgeometry/pipelinechange. InspectactualISA forremoval ofpreWMMAhalfcopywaits, deferredhalfextract andpreservedprefetch; inspectallocatedresources beforeGPUqualification. Ifresourcegatefails, stopandrecordratherthantuneacrossmultipleconfounds. AnyproposedlivenesssavingmustshowwhichSSAvaluesdieearlier; replacingcoldinstructions orassertingemptyhighbitsdoesnotautomaticallyfreeVGPRs.

Ifqualified, reuseexisting eightexpert samebinaryGUcontrolatproductionBF16hiddenedge withuniform128/hot341–342routes, fullbitexactoutputs andbaseline-onlyharnessvalidation. ABBAthenBAAB warmtiming, thenoneATTpassonlyifuseful toverifytheactualmeasuredwaits decreased/moved. Do not claim2xfromsourceorignoreatradeoffnewwaits/VALU. Existingearlygridprefetchwasexact/spillfreebut14–16%slower (+39%VALU), andjouterLDSschedule2–3%slower; neither testedthis specific packed-half completionfence.
