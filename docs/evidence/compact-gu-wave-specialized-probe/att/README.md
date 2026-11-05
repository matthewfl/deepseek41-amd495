# Paired first-dispatch ATT: producer-delivery bottleneck

Session9046 normal0, bothdispatches decoded, lockreleased. Unchanged GDB-qualified binary; all oracles reranPASS. CU1/SIMD0/SE0,64MiBbuffer. Anchored firstbaseline_gu_raw dispatch5 and firstspecialized dispatch6;256independenttiles each. Captured full.textSHA matches frozencontrol codeobject. Allobservedwaves stitch completely/endpgm with161barriers: baseline24×5120WMMA; new12×0WMMA **producerwork** plus24×5120WMMA consumers. Producers are not sentinels. Rawbuffer sizes and fulltrace paths inanalysis.json.

|Observedwave role|Medianresidence ATTunits|Medianstage interval excludingbarrier|Medianstagebarrier latency|
|---|---:|---:|---:|
|Baselineordinaryallwork|1105867|6364.5 (two barriers/K64)|308|
|Specializedproducer|1763622.5|10543.5 (one/K32)|31|
|Specializedconsumer|1771561|3774|6976|

New producerwaves spend little time atbarrier while consumers wait substantially. This supports delivery/producer imbalance in this implementation. The intervals are perwave timelineunits; they overlap acrosswaves and MUST NOT be summed into devicewall/idle fractions. Baseline intervals alternate compute and next-tile publication; its row is not an equalwork K32stage comparison. WorkgroupIDs are unavailable, so rolemedians do not prove exact pairedCTA arrivals.

Actualproducer issueorder confirms the specific sourcegap: fill_bank serializes fourrowgroups. For each, it issues gate/up rawpacketloads, waits for those fields, issues dependent grid/sign lookups, completesRNE and LDSstores before beginning the nextrow's rawpacketloads. It does not reproduce baseline's all-eight-packet registerprefetch. Four repeated next-stage waitsites, each1908hits=12producers×159nextstages:

- PC0x92c68: vmcnt4/lgkm0,586.9stallunits/hit.
- PC0x93220: vmcnt4/lgkm1,613.0/hit; immediately preceding6rawloads0x931f0..0x93218, dependent lookups0x9324c/0x93258 andfollowinggridloads.
- PC0x937cc: vmcnt4/lgkm2,631.3/hit;6rawloads0x9379c..0x937c4, then dependent lookups0x937f8/0x93804.
- PC0x93d78: vmcnt4/lgkm3,681.0/hit;6rawloads0x93d34..0x93d5c, then lookups0x93da4/0x93db0.

These PCs are scalarwaiting for the currentrow's gate/up scale/aux/packedfields before extracting tableindices. Baseline's largestwaits0x97990/0x97abc occur1896times=24waves×79nextK64stages,897.3/883.3stallunits perhit. These counts classify mechanisms, not additive performance fractions.

Consumer topremaining sites include LDSwait0x92a4c/0x92918 and WMMA0x9296c; they are secondary evidence, not grounds to change consumergeometry. A bounded future discriminator would prepare multiple rawrowpackets before dependent lookup/round/store, then require actualISAissueorder and a newregister/residency gate. Current237logical→240allocated leaves little room before the2CTA/WGP threshold; retaining accumulatorv1:v128 means producerpacket additions can still raiseallocation. No such repair or newtest was performed here. The first0.717× result rejects this implementation for integration, not wave specialization universally.
