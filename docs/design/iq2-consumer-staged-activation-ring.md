# Consumer-cooperative activation ring: design gate

This is distinct from both closed designs. The original two-full-bank producer design made four producer waves load G/U **and B**, then all384threads rendezvous everyK32 stage. The weight-only three-bank design made every consumer load its four global Bfragments directly, with8× logical B demand. Proposed control retains four weight-only producer waves and eight consumers, but consumers collectively load each Bpacket once and exchange it through a separate two-bank LDS ring. No crossCTA communication or changed math.

## Exact storage and mapping

BM128/BN128/BK32, halfwordpitch40. Two banksG/U:2×2×128×40×2=40,960B. Two banksB:2×128×40×2=20,480B. Total61,440B. GU arrived/ready/retired arrays each2uint32=24B; B arrived/retired each2uint32=16B; shared abort4B:61,484B total, before compiler alignment (must inspect actual<=65,536). B arrival itself is the publication counter; no separate Bready is necessary if every consuming wave acquires final8×generation after release sequence. Keeping explicit Bready instead costs8B and does not materially change LDS bound.

Let consumerthread c=tid−128 in[0,255]. It owns B row=c/2 and columns16×(c%2)..+15, loading two aligned16B packets. All256threads together cover128×32BF16 words exactly once. Invalid query rows/sourceIDs write zero; padding columns32..39 remain unused. This is8,192logical globalB bytes/K32 versus65,536 in current direct-fragment path. OverK5120:1,310,720 versus10,485,760B/CTA; **not predicted DDR reduction**. Add8,192B LDS writes/K32 and canonical repeated fragment LDS reads instead.

## Protocol and scheduling

Use the qualified LDS-only workgroup release/acquire pattern, all-lane fences and wave convergence, explicit LGKMdrains, relaxed LDS atomic counters. Only initialization uses commonCTAbarrier. GU producer publication/retirement stays independently bounded, nowtwo banks. All inactive tail consumer waves participate in every Bpublication and GU/Bretirement; zero-filled invalid rows preserve tail math.

Seed: consumers load/store Bpacket0, drain, all-lane localrelease, leader increments Barrived[0]. Every consumer waits Barrived[0]>=8, broadcasts status, all-lane localacquire. Four producers independently seedGU.

Forpacket k: consumers acquire GUready and Barrived for current generation, then prefetch their **next** unique Bpacket into eight raw32bit registers (ifk<159). Ascending twoK16 currentWMMA reads currentGU/B LDS. After last currentfragment read, explicit drain and all-lane localrelease precede leader GUretired/Bretired increments. Before storing prefetched packetk+1 to itsbank, wait that bank's previous generation B retirement (all8waves), acquire locally, then store/drain/release/incrementBarrived. Consumers may retire current LDS after all needed fragments are register-owned, but first control keeps retirement after currentmath for simple correctness. Producers independently waitGUretired before reuse. No producer waits for B and no consumer waits for futureGU while holding a bank another role needs: protocol has no circular ownership dependency.

Abort uses existing cooperativeboundedpoll plus persistent perCTA error status. Every wait checks shared abort; no timed output accepted after abort. Release sequence must aggregate all8consumer arrival stores, not just leader's own stores.

## Resource and evidence gate

DirectB eightfragment registers are replaced by LDSfragment loads plus nextuniqueBpacket eightwords. Extra long-lived8VGPR may overlap existing register lifetimes;191logical currentcandidate leaves headroom under240allocated gate but this is not a resource prediction. Weightproducer decoder unchanged; reducingGU banks3→2 reduces producer lead distance and can offset activation savings. Actual compiled metadata/ISA must show private0,scratch0,LDS<=64KiB and real DS vector payloads, no divergentCTAbarrier or premature global-load completion before currentmath. No occupancy gain is assumed.

Original ATT producer activation waits and common rendezvous are evidence against merely restoring old staging, not against this consumer-owned exchange. Current directB ATT has11.77M overlapping activation-dependent stall units in24consumers, but local-fence variant still loses. Those cannot be converted to a time saving. This design removes a concrete7/8logical globalB load population at the cost of LDS reads/writes and8-wave handoff; substantial gain is possible but unproven, no2× claim.

## Bounded validation sequence

First independent integer fixture:160packets,twoGU+twoBbanks,256CTAs, allpayload/row/padding CPUexpected checks, tails1/17/64/97/127/128, variedproducer/consumerdelay, threeback-to-back capturedreplays and cooperativeabort. Explicit counters/checks prove every bank reuses only after8retirements, allinactivewavesprogress. Inspect compiler resources and actual DS instructions before running.

Only after protocol qualification: standalonecandidate CU plus frozen module baseline, same canonicalIQ2 decoder/ascendingK16/rawF32G/U. Full97/64/128 outputwordbitexact,64FP64spots/case,persistentstatus0, then pairedABBA including allinitialization/counterwork. FullFFN/serving claims remain separate. One fixed design, nogeometry/precision variants. Existing frozen artifacts stay immutable.
