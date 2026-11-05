# Representative server CPU stacks + HIP API timeline: prepared plan

**PREPARED ONLY. No launch, GPU work, build or system-permission change.** Root has verified installed signal-based `gprofng collect app -a off -p 10` on the actualGGMLQ_B fixture, with normalexit/full67M-wordbitwise/FP64checks. Artifacts `~/.cache/ds41-runs/parent-cpu-profile-probe/qb.er` and`qb-driver.log`. This bypasses the prior perf denial; **no administrator/root permission is needed for this plan**.

## Frozen configuration and bounded workload

Reuse the existing `prefill1000/four128k-current-marker-profile-v1/{launch.py,control.py,profile_clock.py,diagnostic_driver.py,server.toml}` protocol, but create a NEW artifact directory `prefill1000/four16k-cpu-hip-profile-v1` with a fresh immutable runtime snapshot. Freeze exact sourceHEAD, executable/shared-libraryhashes, configuration and effectiveenvironment after all intendedruntimechanges are built. Do not overwrite prior runtime/experiments. Preserve401408context×4slots,2048memberchunks,precision/power/8GiBguard andexistingformation/preflightchecks. One fresh4×16384diverseprefill-only wave, oneoutputtoken. No cachedprefix replay. This is attribution, **not full128Kthroughput qualification**.

Existing controller command becomes:

```text
python3 diagnostic_driver.py --url http://127.0.0.1:8142 --streams 4 --context-tokens 16384 --prefill-only --workload diverse --deadline 900 --output control16k
```

Readiness remains separate from that HTTP deadline (existing900poll controller permits~6mininit). Stop only the authenticated snapshotnative after requests/receipts complete, as existingcontroller does. A failedreadiness or formation guard must produce an invalidreceipt, not silently benchmarkordinaryfallback. Expectedruntime~minutesstartup plus~160sprofiledworkload; no4×128Krerun.

## Exact wrapper ordering

Let`SERVER_ARGV=ServerConfig.read(server.toml).command(snapshot/runtime/ds41-server)`. Build argument arrays; do not shell-reparse them. `SDK=/home/llm-server/.cache/ds41-sdk-attach-7.14`.

```text
gdb --batch --return-child-result
 -ex 'set pagination off' -ex 'set print thread-events off'
 -ex 'set auto-solib-add off' -ex 'set debuginfod enabled off'
 -ex 'handle SIGPIPE nostop noprint pass'
 -ex 'handle SIGTERM nostop noprint pass'
 -ex 'handle SIGPROF nostop noprint pass'
 -ex 'handle SIGUSR2 nostop noprint pass'
 -ex run -ex sharedlibrary -ex 'thread apply all bt' --args
 /usr/bin/python3 SDK/bin/rocprofv3 --rocm-root SDK
 --kernel-trace --hip-trace --marker-trace
 --disable-signal-handlers true --output-format csv
 --output-directory ARTIFACT/sdk --output-file cohort16k-cpu-hip --
 /usr/bin/gprofng collect app -a off -F off -p 10 -y USR2
 -o ARTIFACT/cpu.er -- SERVER_ARGV...
```

Installed2.47CPU-only`-n`dryrun verifies`-p 10 -y USR2 -F off -- /usr/bin/true`:10msclockprofiling,pausedinitialstate,SIGUSR2(12),nochildfollowing,and`--`accepted. Thejoinedspelling`-p10`isREJECTED; use twoarguments. `-a off` avoids archivinglargepayloads; snapshot+maps remain available. `-F off` confinesCPUcollection to native target, notSDK/GDBdescendants. `-p 10` means10msPCsampling; this is alreadyverified onQ_B. Noheap/I/O/synctracinginitially. `-y USR2` startsCPUcollection **paused** and togglesitwithSIGUSR2; installedhelp explicitlydocumentspauseddefault. Do notuse`-t` duration: it could expire during6minstartup. `SIGUSR2`/`SIGPROF` mustpass throughGDB; sourceaudit foundnoserverusesofthesesignals.

SDK must wrapgprofng, andgprofngmustwrapactualnative, to receive SDKpreload while collectingnativeCPUstacks. The COMBINEDwrapper anddelayedresume are not yet jointlyqualified: first run one tinyexistingGGMLQ_B pilot withsamewrapper, source/libraryhashes/oraclesretained, to verifyLD_PRELOADcomposition, normalexit, SDKkernel/HIPoutput andnonemptyCPUfunctions. That costsseconds, nofullmodel. Also verifycollectorSIGUSR2pause/resume onpilot. Do not spend6mininit discovering a collectorcompositionerror.

Environment remains `config.environment(profile=False)`, frozenruntime+ROCmLDpaths, `LUCE_DS4_ROCTX=1` for the alreadyusedhostmarkers, `LUCE_DS41_PROFILE_DECODE_ONLY=0`. Keep rosterdumpOFF. Record allLUCE/GGMLflags exactly. Do notintroduceSDKselectedregions gating: currentserverhasnodecode-independentprefillresumehook; usingselectedregionswithoutaqualifiedresume could silentlycollectnothing. Thus SDKtracesstartup too; CPU -y suppressesstartupCPU samples. Separate rawstartup rows offline withHTTP/markerclipping. HIP APItrace growsrawfiles; recorddiskusage anddo notloadallCSVs intoRAM.

## Controller sampling gate and clocks

After health200, authenticatePID through`/proc/PID/exe == snapshot/runtime/ds41-server`, and preservePID/starttime/maps. Requirepausedcollectionexperiment/log initialization withoutcollectorerrors. Recordmonotonic/realtime immediatelyaround `os.kill(native_pid, signal.SIGUSR2)`; send ONLY to authenticatednative, nevergprofng/GDB/Python. This resumesCPUcollection. Start the4requests immediatelyafter thisreceipt. Afterrequestsfinish, recordtimestampsaroundsecondSIGUSR2 to pauseCPUcollection, thenfetchmetrics/clockcalibration/terminalreceipts andcleanSIGTERM exactlyas existingcontroller. Do notsend signalsduringunreadyinit. gprofngtimestamps need mapping toSDKtime: preserveexperimentheader/starttime plusresume/pause dualclocks and existingSDK queryclockcalibration. Functionsums excludeinit even if cross-toolnanosecondalignmentremainsapproximate.

First band canincludeallocatorwarmup; analyze steady bands work_id2048,4096,8192,12288 separatelyusingactualmarkers. Scopeisobservedlayers/effectivewidths, notassumed40equalpasses. Ifgprofngtimefilterscannotbealignedreliably, reportallpostreadyCPUfunctions/callers andseparatelyHIPmarker-gaps; do notassignPCsamples toanindividual2msGPUgap.

## Readout and decision gates

Initialoffline commands:

```text
gprofng display text -functions ARTIFACT/cpu.er
gprofng display text -calltree ARTIFACT/cpu.er
```

Preserveexperimentheader/log andprocessmaps; identifyexecutionownerTID fromcohortmarkers (previously366096, neverhardcodeit). Resolveinclusive/exclusiveCPUstacks under `ggml_backend_graph_compute`, BLAS call setup, allocators, `ggml_cuda_synchronize`/HSAwait/polling, Engramworkers andcollector itself. AggregateCPUtime isnotwalltime; workerthreads canaddCPUsecondsconcurrently.

UseSDKHIPAPIrecords tocorrelatekernelCorrelation_Id withlaunchingthread andAPIintervals; retainunknown/unmatched IDs. For conversion→nextdequant gaps, classify (a)withinlonghostAPI call, (b)betweenAPIcalls, (c)explicitstream/eventwait and(d)unknown. CPUstacksdistinguishspinningpolls fromgraph/BLASsetup whereavailable. OverlappingCPU/GPU/APIdurations mustnotbesummed ascriticalpath. Profileeffects remain explicit; no unprofiledspeedupclaim.

A lever is justified only after repeatedsteady-band evidence: prepare/retainexecutionplans ifhostgraph/BLASsetup dominates; removeunneededhostroundtrips ifAPI synchronization dominates; overlapindependentwork only withSUMadmittedowners ifCPUinputs gateGPU. CurrentGPUabsence195s cannotalonebridge388→1000TPS, andlowglobalbandwidthdoesnotproveCPUcausality.

## Concrete scripts and qualified combined pilot

`bench/prepare_server_cpu_hip_profile.py` now generates snapshot/launcher/controller scripts from existing protocol, withsourcecommit/buildsessionauth andsyntaxchecks. Preparedactualartifact `/home/llm-server/ds41-benchmarks/prefill1000/four16k-cpu-hip-profile-v1`; exactscriptcopies/PLAN in`artifact-scripts/`. Declaredcombinedruntimecommit1cd8f8fbf9256d48f6af1b2521fc4de176892176/build10369. Rootbuildcompleted; no runtimechanges through39604f1c. Runtimecopy/serverlaunch are NOT performed by preparation. Rootnextcommands: `python3 ARTIFACT/snapshot.py`, thenlaunch/controller aslistedPLAN. ControllerauthenticatesnativebeforeeachSIGUSR2, recordsdualclockgateevents, andpreservesexistingformationguards/health/terminalprotocol.

`bench/run_cpu_hip_qb_pilot.py` executed58674 normal0 underflock-w300/timeout90. GDB→SDKkernel/HIPAPI/marker→gprofng-aoff-Foff-p10(twoargs)-yUSR2,r→existingactualGGMLQ_B--run. Full67,108,864wordoutputbitexact,FP64samplemaxabs0. BothSDKkernel/HIPAPIrowsnonempty andgprofngCPUfunctionstable1.240CPU-secondsnonempty, includingrealquantization/libhsa/runtimefunctions. Thisqualifiescollectorcompositionandnormalexit; pilotstartsresumed, whileinstalleddryrunqualifiespausedUSR2syntax. `combined-pilot-result.json` preservesexactarrays/environment/hashes. No fullmodelwasloadedandno newkernelwasbuilt.
