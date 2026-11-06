# Fixed single-projection shared-B ring: fair negative control

ONE independent cbf672e1 prototype.512threads,8producer+8consumerwaves;2singleA K64 banks+1consumerBbank,pitch72;80packets. Integer53109 followedboundedGDB passes allsix1/17/64/97/127/128tails,256CTAs×80packets×3capturedreplays,delays,payloadchecks/finalcounters/abort. Integer79VGPR is not mathoccupancy evidence.

Math21984/host2487/GDB58760 allterminal0. Actualmath132logical→144allocated,55,340B LDS,0private/spills/actualscratch,DS payload. UniqueBnextfourb128loads0x30cc..0x30e4 precede current8WMMA0x31b8..0x32fc withoutinterveningVMEMdrain. K64canonicalIQ2 decode/BF16rounding/ascendingK16order preserved. AllrawG/Uwords97/64/128bitexact against frozenrawreference,64FP64spots/case,status0. ThenallBF16hiddenwords bitexact against **actual canonical fused GU** foreach tail.

Primary ABBA uses production mmb_routed_glu_kernel<128,128,32,64,48,true> extractedfromhashpinnedbc393frozenDSO,store_f32=false,DhBF16. Candidatecharges **two** F32projectiondispatches,allG/Umemorywrites,postkernelreads andcanonicalDS4clamp/SwiGLU/BF16hidden. Result4.98885mscanonicalversus5.64480mscandidate,0.88380× (13.15%moretime). Warmwindowdrift retained. RawdiagnosticG/U timings are **not** primarybaseline. Resourceprintbaseline252VGPR refersraworaclefunction, notcanonicaltimedkernel; plan recordscanonicalmodule/symbol. Bufferowner172MB includesnewhidden/maps; oldORACLEprintedownerpredates them and iscorrected inreceipt.

No integration/sweep. ComponentATT is the next explicitlyauthorizeddiagnostic, notanotherkernelvariant. Cachedshared128rowX/256independentweighttiles/raworacles do not establishfullFFN/TPS oractualmixedroster performance. Baselinecanonicalinput/outputstrideandtailcontract are explicit in preparedhost; no activationprecision shortcut.

Preparation: first prepare_async_ring_module_control.py with compact_gu_single_projection_ring.cu, then prepare_single_projection_ring_host.py --output <artifact> --canonical-hsaco <frozenbc393mmbbundle>. Compile commands are inplan; helpers neverlaunchGPU. Allsource/binary/ISA/codeobjecthashes retained.
