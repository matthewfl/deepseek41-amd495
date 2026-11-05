# IQ2 compact GU already uses packet grid loads and LDS stores

Source/retained ISA/ATT only; no GPU, build or candidate. Native's recent scalar-code/scale packetization improvement must not be generalized to compact IQ2 from source syntax alone.

Current compact decoder in mmb.cu (IQ2-prefetch fused GU `store_lds`, around623) spells `const uint8_t *grid=(uint8_t*)(iq2xxs_grid+code); for j<8 ...`. Existing complete baseline GU ATT at ~/.cache/ds41-runs/iq2-gu-att/stats_ui_output_agent_62323_dispatch_7.csv proves the compiler already packetizes this:

- PC0x517a2c `global_load_b64 v[23:24],v15,s[2:3]` loads an entire8-byte grid entry in one instruction. The address is the8-byte indexed grid table, not eight dependent scalar globalbyte accesses. Byteextract/sign/floatmultiply/softwareBF16round follow it.
- PC0x517a3c `global_load_d16_u8 v22,v28,s[0:1]` loads one sign-table byte for one8-weight packet. This is a separate lookup dependency, not eight scalar sign loads.
- PCs0x519380/388/390/398 etc `ds_store_b128` write eight decoded BF16 values perstore. There are ZERO ds_store_b16, ds_store_b16_d16_hi, ds_store_b32 or ds_store_b64 sites in the captured baseline GU function.
- CompressedIQ2 payload prefetch itself is one `flat_load_b64 ... offset:2` perpacket plus F16blockscale. Theoffset2 is the canonical IQ2 block layout, not proof of eight bytecode loads.

|Opcode|Static sites (initial+loop)|Observed hits|
|---|---:|---:|
|global_load_b64 grid|16|10240|
|global_load_d16_u8 sign|16|10240|
|flat_load_b64 compressedpacket|16|10240|
|ds_store_b128 decodedweights+activation|24|15360|
|ds_store_b16 /d16hi /b32 /b64|0|0|

Counts close exactly for16observedwaves×80K64stages:8weight packets/stage (fourrows×gate/up) =>10240 grid/sign/payload loads each;8weight+4activation16-byte LDS packets =>15360 stores. Initial eight sites plus eight loop sites reflect first-stage priming versus repeatedstages, not doubledpacket traffic. These are observedwave instruction counts, not DDRbytes or wholeGPUidle. Fulltrace coverage and previousfailed earlylookup/AoSoA controls remain separate evidence.

Therefore forcing a uint64/uint2 grid read or packeduint4BF16store would reproduce the compiler's current instructions. It offers no supported largeinstruction reduction and is not worth anotherprototype. The remaining grid/sign dependency, eight decoded F32products/softwareBF16rounds, address/control and WMMA/LDSdelivery are real costs, but proposedpreexpandedgrid/sign/BF16table/earlylookupcontrols already tested those different representations/schedules without materialwholeFFNgain. Do not reopen them under the name packetization.

Q2down has noIQ2 grid/signcodebook. Its separate genuineprivatearray/SROA defect was fixed by productiond39802f; thatpacket/scratch improvement was alreadyqualified and is not a new compactGU opportunity. No claim is made that allQ2 arithmetic is optimal.

Decision: native8scalarloads→packet win does NOT expose an equivalent missing compactgrid/store optimization. No newkernel source recommended from this audit. JSON preserves PCs, originalstats hash and countclosure.
