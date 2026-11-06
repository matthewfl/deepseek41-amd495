# Consumer-owned activation exchange: integer protocol pass

Implements37da4bd2 ownership with independent two-bank GU and two-bank B. Four producerwaves only writeGU; eight consumers uniquely fill B, acquire all8arrivalreleases, read independently, then retire both. LDS-only all-lane fences/drains preserve qualified local protocol. Inactive consumerwaves continue every publication/retirement. Only initialization uses commonCTAbarrier.

Compile39957 then resource-qualified boundedGDB pass. Diagnostic-only final Bcounter exposure added and compiled/run in36746: all six1/17/64/97/127/128 wave-activation tails,256CTAs×160packets×3back-to-back capturedreplays, variedproducer/consumerdelays, allweights/Bpayload CPUchecks and independentchecksum, GU **and B** finalgenerations pass. Cooperativeabort terminates everythread with no timeoutbit. Initial artifacts retained separately.

Actual resources66VGPR,61,484B LDS,0private/spills; payload accesses use DS, no actualscratch. Integerfixture does not qualify realGU arithmetic, prefetch scheduling, achievedoccupancy or performance. Next permitted stage is independent smallmathCU/resource gate, unchanged geometry/codec/ascendingK16/output, then matched numerical control only after review. No serving integration.
