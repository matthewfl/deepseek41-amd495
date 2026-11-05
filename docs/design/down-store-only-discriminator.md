# Prepared store-only actual-roster discriminator (UNQUALIFIED)

Source prepared; not compiled or GPU tested. bench/prepare_down_store_only.py extracts exactcurrent mmb_store_tile and hashesit, appends standalone bench/down_store_only.inc. No fullmmb/GGMLlibrarybuild needed, HIP256threads. Actualsnapshotvaliddescriptor counts427BIG/134SMALL, sourceIDspermutation49152rows, D5120. Preserve BIGBM128BN128WTM32WTN64 and SMALLBM128BN64WTM32WTN32, epiloguefragmenti/jorder, pairbarriers and exactfloat4stores. Onlydestinationmap contents change, samekernel/map/output pointers. Scatterarmactualids_dst; orderedarmidentity(expertorderedroute rows). No weights/matrixbody.

Syntheticaccumulators use deterministic finite nonzeroF32bits keyedbyorderedroute+feature; CPU inversepermutation computes every251658240outputword independently, streamed32MiB readback. Outputs are rowpermutations, not equalbyteorder; bothmustmatch their exactCPUoracle. Timingnormalmode ABBAwarm passes; armargument restrictsfirstcalls forcounterselection. Outputlogical1006632960B/arm. No initialGPUmemcpyofexpectedoutput.

Importantlimitation: only8KiB perwaveepiloguestage retained, notfullmatrixLDS/VGPR/occupancy or precedingcachetraffic. SyntheticaccumulatorALU occursinplaceofmatrixbody. Control comparesmap/storetransaction effects, cannot prove epiloguefractionof88msrealDOWN. Firststore profiling mayincludecompulsoryownership effects; collectwarmtimingsseparately. ProductionhelperBF16branch survives sourceextraction but compilerdeadpath(Dhnull) andactualF32store roundingunchanged.

Proposed commands afterrootreview/windowrelease:

```sh
python3 bench/prepare_down_store_only.py --output ~/.cache/ds41-runs/down-store-only --build
# Under exclusive GPU flock/GDB:
~/.cache/ds41-runs/down-store-only/down-store-only ~/.cache/ds41-runs/actual-prefill-roster-v1/snapshot/layer8-position2048
# Counter-only runs use trailing scatter or ordered; regex down_store_only,
# iteration1 per BIG/SMALL symbol; twoGCEAevents read/write thenALWAYS/STALLED.
```

No counterrun/build launched by sourceprep. CurrentLLVMgfx1151 preprocessor confirms __has_builtin(__builtin_nontemporal_store), but this does NOT prove a usefulcachepolicy lowering. RetainedactualFFNISAshows global_store_b128 withoutprintedcacheflags. AnyfutureNTexperiment requiresone-objectISA/cachebitsinspection pluscalibratedrequestcounts; nohintvariantincludedhere.
