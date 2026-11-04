# Active prefill snapshot ownership qualification

PASS, terminal0. Corrected fixture8266b8d with actual native loading/publication, compiled/linked against fresh paired root headers/archive/libraries and run under shared exclusive GPU flock. No model or FFN GEMM executed; D256/H256/E6 one-layer synthetic native payload104448bytes before allocation alignment.

Checks passed:

- Real `request_upgrade` publication makes expert2format4, leaves others16, and all six published addresses equal its immutable PinnedExpertStorage projections.
- Active snapshot captures a nonzero active layer epoch while legacy preferred snapshot remains epoch0. This is precisely the provenance distinction missing from bulk prefill previously.
- Native demotion advances active epoch and drains registry retired events. Historical active snapshot still keeps native weak owner alive and optional physical byte count unchanged.
- Releasing the historical snapshot permits owner expiration and physical byte refund to0. Other preferred/current compact snapshots do not retain the obsolete native payload.

The initial test disabled auto promotion, thereby disabling `schedule_wanted` even for explicit `request_upgrade`; that excluded failure is retained in the separate mixed-graph evidence. Correction enables scheduling in this isolated test only; it does not change serving policy. Stage logs show publication, demotion and release/refund each completed.

Exact compile/link commands, fixture/binary hash, registry header/archive/library hashes and raw result accompany this note. This tests active immutable native version ownership; canonical VMM group ownership continues to use the existing catalog acquisition path and has separate coverage tests. No full serving allocation, quality, coordinator throughput or1600TPS claim.

```sh
python3 bench/run_check_packed_prefill_ffn_numerics.py --case lease --build /home/llm-server/ds41-adaptive-runtime/build/server --source-root /home/llm-server/ds41-adaptive-runtime --output /home/llm-server/.cache/ds41-runs/active-prefill-lease-fixed --run
```

The accepted run held the shared flock around BOTH private compilation and the timeout-wrapped binary execution to serialize with other agents. Lock was released immediately after terminal.
