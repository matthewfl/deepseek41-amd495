# Retained Q2 XOR resource-gate revalidation

The previous compile-only gate was too restrictive to establish a resource regression. One authorized **module-only** HIP query, using the existing K32 query executable, completed normally in~0.15s under both shared locks. No build or kernel launch/timing. Current baseline is exact Q2BIG in frozen c382e331… module, NOT a GU substitute; retained candidate is a32b12dd… . Pins unchanged.

|Exact Q2BIG BM128/BN128/WTM32/WTN64|HIP NUM_REGS|LDS bytes|private bytes|block threads|API predicted blocks/MP at256,dynamic0|
|---|---:|---:|---:|---:|---:|
|Current production Q2|169|36864|0|256|1|
|Retained XOR layout|207|32768|0|256|2|

Existing query accepts3 functions, so its third slot repeats candidate; attributes/prediction agree. Reported device is wave32,20MP,64KiB shared/MP,196608registers/MP. These are module API predictions, not achieved residency or a global utilization claim. Compiler metadata remains baseline169logical/217occupancy-adjusted/Occupancy6 versus candidate207logical/Occupancy7. Those different fields must not be treated as measured resident waves or an argument to override the actual query with an arbitrary192 threshold.

Offline current c382 Q2BIG body equals the retained baseline4271 instructions after ONLY LLVM local basic-block prefix normalization. This validates compatibility with current production. Candidate4337 entries has identical32-WMMA opcode sequence and ordered331 wait/barrier/gl0-invalidate entries. It retains paired A8B stores and B16B stores. Source changes padded72 LDS rows to fixed64-row XOR mapping and reorders paired A payloads for row parity, independently mapping kk andkk+8. Geometry, K64, codec/arithmetic expressions, BF16/F32 edges, guards/owners and epilogue remain unchanged. Compiler produces additional integer address/select work (+40XOR,+32cndmask,+19lshl_add,+11lshlrev among other changes);2fewer F32mul entries and changed packing mean this is NOT pure address-issue isolation.

Prior CPU bijection/inverse/alignment proofs still apply, but gfx1151 b128 bank service phases remain unproved. No GPU numerical qualification or speedup is established. The API1→2 block prediction is a credible resource difference worth root's separate numerical/timing decision; added instruction/bank costs may erase it. No variant was invented or tested.

`bench/check_q2_xor_module_revalidation.py` reproduces offline compatibility checks against pinned local artifacts and parses the saved query. Plan contains exact command/function names and hashes. Query output and original compile-only rejection remain preserved; this receipt corrects the interpretation, not its historical data.
