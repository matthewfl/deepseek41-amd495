# Wave-specialized compact GU: first compile gate

ONE privateNT384 probe: four producerwaves fill alternateBK32 LDS bank while eight consumerwaves compute current canonicalIQ2/BF16 GU. BM128/BN128/WTM32/WTN64, K5120, pitch40half/80B alignedrows; two banks61,440B. Shared lexical seedbarrier plus160stagebarriers, no barriers in divergent role branches. One stage barrier both publishes next bank and retires current reads. Next stage cannot overwrite a still-read bank. No asynchronous-copy/undef/metadata manipulation.

Compile18722 normal0, no GPU:237VGPR→240allocated,42SGPR,0private/spill/scratch, WGPmode1/wave32. Theoretical2workgroups/WGP uses24waves/6SIMDwaves×240=1440≤1536registers/SIMD and122,880≤131,072B LDS. This is a bound, not measured occupancy. ISA has16static WMMA instructions rolled across twoK16steps×160stages=5120calls/consumerwave. Producerwaves issue none.

Consumeraccumulatorsv1:v128 remain live during producerbranch; the compiler did NOT achieve max-only accumulator/decoder allocation. Decoder reuses consumerfragment registers instead, and the total still meets the resource threshold. Commonbarriers at0x2bb4(seed)/0x2bec(stage), stagecount160. This is distinct from closed9161d7e same-wave two-bank K32: that implementation made everywave decode andmatrix, and spilled344privatebytes/181VGPR. Pitch36 is not a safe replacement:72B rowpitch violates existing16B uint4 alignment.

Outputs here are raw F32gate/up matrices solely to keep all accumulation observable. This is compile/resource evidence only; no numerical, timing, SWIGLU/hidden, production admission or serverTPS claim. Next gate is matched normal K64 reference arithmetic plus canonical CPU decode/FP64 spots, then many-independent-tile timings with owner/cache scope explicit. Root separately qualified common-barrier synchronization in1865085f.

## Matched normal-GU numerical/timing gate

Build27341/GDB25124 normal0. Independent review and root synchronization fixture pass. Generated candidate offsets weight/input-ID/output pointers byblockIdx; every tile owns distinct outputs and weights.256independentM128/K5120 quantweightpairs occupy86,507,520B; the1,310,720B BF16inputowner is shared across expert tiles (explicit cached-activation scope). Totalfull-case deviceowners155,058,176B, not a productionmemory claim.

Both arms emitrawF32gate/up. Reference is normalK64 productionhelper throughaccumulation, only its finalepilogue adapted to the same raw outputcontract—not preloaded/codec-free. All8,388,608rawwords percase match bitwise forN128/97/64 and remainfinite. Independentcanonical CPUdecode/BF16 inputs produce64FP64spots/case, worstNMSE7.103e-11 andmaxabs2.031e-5. Candidate237VGPR/61,440LDS/private0 vsreference252/55,296/private0.

Fouralternating eventwindows give median4.919969ms baseline /6.859862ms new, ratio0.7172× (new39.4%slower). Per-window samples are retained, not just one timing. This control does not support integration, and does not establish universal failure of producer/consumer algorithms. Sharedinputcache, rawF32outputcontract, matrixsize128 and nonproductionexpert roster limit transferability. A paired ATT discriminant is next before any new implementation.
