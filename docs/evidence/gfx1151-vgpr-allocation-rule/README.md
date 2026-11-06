The 169 logical versus 224 descriptor/SDK VGPR discrepancy is explained by the exact installed compiler's deliberate occupancy padding. Local clang reports AMD22.0.0git commit f58b06dce1f9c15707c5f808fd002e18c2accf7e. This audit only reads retained assembly and that commit's primary source; no build or GPU operation occurred.

At that commit, [AMDGPUAsmPrinter.cpp](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/AMDGPUAsmPrinter.cpp#L1074) sets emitted VGPRsForWavesPerEU=max(actual,1,getMinNumVGPRs(MaxWaves)). [AMDGPUSubtarget.cpp](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/AMDGPUSubtarget.cpp#L186) clamps requested/default maximum waves to static LDS/workgroup capacity. AMDGPULowerModuleLDSPass records actual static allocation in amdgpu-lds-size. The existing minimum-one launch bound does not negate this maximum occupancy clamp.

[AMDGPUBaseInfo.cpp](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1347) distinguishes physical allocation and descriptor encoding granules. gfx1151 explicitly enables Feature1_5xVGPRs: wave32 has1536 total normalized registers/SIMD, physical allocation granule24, descriptor encoding granule8. Wave64 uses768/12/4 respectively. For maximum W waves, define A=alignDown(1536/W,24), B=alignDown(1536/(W+1),24); minVGPR=1+min(A-24,B), subject to addressable-register and maximum-wave guards/recursion in getMinNumVGPRs.

For Q2BIG W=6: A240,B216, minimum217. max(actual169,217)=217; descriptor ceil(217/8)-1=27, encoding224. Physical allocation rounds224 to240. Therefore descriptorfield27 is consistent, and logical169 alone cannot predict residency. Retained actual compiler comments independently say NumVgprs169, NumVGPRsForWavesPerEU217, Occupancy6, LDS36864.

|Retained kernel|Logical|Before descriptor encoding|LDS bytes|Compiler occupancy|
|---|---:|---:|---:|---:|
|Q2 BIG|169|217|36864|6|
|Cached-selector GU BIG|253|253|55296|4|
|Native DOWN BIG|115|169|27648|8|
|Native DOWN SMALL|85|85|18432|14|

GU actual usage dominates the floor. The min-register routine caps/recurses at addressable256; it cannot always encode a requested very-low wave ceiling through register padding. Native BIG supplies a separate direct example of inflation (115→169), while SMALL does not inflate. Compiler occupancy is a resource model, not measured simultaneous residency.

Conditionally, reducing Q2 LDS to32768 at the same256threads makes the static ceiling four workgroups/eight waves per SIMD. The floor then becomes169; if logical usage remains169, encoding becomes176 and physical allocation192, sufficient for eight waves by the VGPR capacity model. Thus both LDS and automatic register encoding can change together. This does not establish that removing padding or introducing XOR addressing preserves bank behavior, instruction costs, register count, outputs, or performance. No layout is proposed or implemented here. Existing closed CK/tile/layout controls remain negative evidence and are not reopened by this source rule.

The retained rocBLAS Q_B trace reports128threads, LDS51200 and SDKVGPR256 (physical round264). Its two-workgroup LDS ceiling corresponds to two waves/SIMD, but its Tensile assembly-library provenance does not establish LLVM padding. Even LLVM's256-addressable guard prevents using arbitrary inflated registers to enforce that low ceiling. This comparator cannot be interpreted as unused shader registers being available to remove automatically.
