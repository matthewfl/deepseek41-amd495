# Same-size IQ2 SOA control: exact, no material gain

Sourcebb92da7, sourceplan cf50a35. Session96049 terminal0 under one nonblocking exclusiveGPU/buildflock, oneprivateMMBTU compiler process, no concurrentheavywork/mainlibrarymutation. Retained quantized codes/auxbits and F16scale bits exactly, transpose only toK64-major/outputchannel-major codes plusK256-major scales. Same48,660,480B encodedgate/up bytes for eightcompactexperts48..55; originalcopy andSOAcopy separatelyallocated. Productionunchanged, no native/unselected duplicate work.

Maintained8192-row roster membership exactly: uniform128routes/expert1024selected, hot341–342routes/expert2734selected. Same BF16activation rows, BM128BN128WTM32WTN64 fusedGU, ascendingK16WMMA, activation/clamp/rounding and descriptorownership. Native/otherexperts omitted symmetrically from both standalone stages. CPU inversepack byteexact,188,743,680 independently CPUchecked decodedBF16words exact, fullfiniteGUoutputs9,437,184B uniform/25,196,544B hot bitwiseexact. No fullGGMLcapture/journal/wholepipeline claim; no output equation or quantization policy change.

|stage|original ms|SOA ms|gain|
|---|---:|---:|---:|
|uniform|2.931320|2.863281|1.024x|
|hot|7.600840|7.397600|1.027x|

ABBA thenBAAB eight eventrounds, each median7warmcalls; reported uppermedian of4roundmedians/variant. CPU pack+inversecheck23.982ms and SOAupload0.946ms separately outsideGUevents, not claimed amortized/cache benefit. Verification uses temporary377,487,360B BF16storage, not a runtime weightcache. This is a CPUverified deterministicunique synthetic compactpayload, not actualGGUFmodelweights.

Measured~2–3% is not a substantial win and does not support a production repack or furtherlayout sweep under the currentgoal. Staticresources adjacent distinguish original andSOA with samegeometry; any code/address changes are part of thissinglecontrol. One-timefullmodellayoutreplacement would requireeveryload/restore/reclaimpath and allocationproof; notproposed. No claim of2x requesttraffic or2xGU follows from simplifiedsector arithmetic.

Reproduce only in coordinatedfreewindow: `python3 bench/run_iq2_soa_gu_control.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output PRIVATE_OUTPUT --run`. Default preparesonly. Exactcommands and copiedpairedlibrary/object/source hashes adjacent. No followuptest queued.
