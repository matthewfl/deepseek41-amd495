# Actual full GU TAIL guard control

Private diagnostic only; no production changes. Actual canonical IQ2 weights, BF16 inputs, E8 representative experts with128routes each on actual fourstream8192token uniform roster. BM128/BN128/WTM32/WTN64/K5120 unchanged. Baseline helperTAIL=true versus candidateTAIL=false, explicitly passed through the diagnostic wrapper (not merely an unused public template). Full128roster is checked before launch; no ragged/tail production eligibility claim.

Compile40010 and GDB97429 terminal0. Full2,359,296F32 outputs bitexact between modes; baseline also exact against original production helper and independent CPUdecoded BF16-weight reference. Actual HIP attributes BOTH253VGPR,55,296B LDS,local0,activeblocks1/CU; codeobject private0/spill0, actual scratchinstructions0.

ISA candidate removes EXEC guard traffic between its16staticWMMA instructions: baseline13saveexec+13execbranches+13restoreexec in that static interval, candidate0. Neither has explicit s_waitcnt_depctr or s_delay_alu there, so an explicit dependency-counter flush mechanism was NOT observed. Other load waits/control remain. Wave-tail predicates are logically uniform perwave but expressed through vector-derived wave indices; this audit does not pursue another compiler-uniformity variant.

Four rotating ABBA windows, each>=150ms/mode: baseline713.426315ms/255launches=2.79775026ms; candidate687.413483ms/251=2.73869913ms:1.02156x. Warmup/thermal drift across windows affects both (approximately2.90→2.64ms); this is a small component result, not a major system opportunity or serving gain. Guard removal is real but does not explain the raw43TF versus GU gap. No integration recommended and no follow-up geometry/guard variants queued.

Reproduce compile-only: `python bench/prepare_gu_fulltile_control.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output /home/llm-server/.cache/ds41-runs/gu-fulltile-control --compile`. Inspect ISA/resources before separately coordinated GDB under shared flock. Unique artifacts retain source/binary/ISA hashes. Uses the maintained sustained timing body from prepare_gu_k16_delivery.py; no dependency on generated temporary files.
