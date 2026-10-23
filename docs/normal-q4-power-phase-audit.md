# Normal q4 qualification power phases

Source: `/home/llm-server/.cache/ds41-runs/decode17-normal-arena-fixed-q4-final`, results finished 2026-10-23 07:41:08Z, git f6a9faf. This is the untraced arena-enabled normal HTTP run: cold prefill 512.35 tokens/s, cold decode 12.26 tokens/s (acceptance .42515), continued decode 16.98 tokens/s (acceptance .71186). The decode goal remains unmet. No hardware or OS settings were changed for this analysis.

[Compact evidence](evidence/normal-q4-power-phase-summary.json) includes input SHA256s, exact monotonic windows, sample counts, all min/median/mean/max values, and unsigned counter deltas. Reproduce with `python3 tools/diagnostics/analyze_normal_power.py /home/llm-server/.cache/ds41-runs/decode17-normal-arena-fixed-q4-final`. Original 395-sample JSONL retains each raw 264-byte v3_0 table. ABI/order and unsupported STAPM fields are documented separately in [the hardware audit](gfx1151-power-metrics-audit.md).

## Clock alignment and limits

No UTC-to-monotonic conversion is used. The power sampler records Python `time.monotonic_ns`; server `ds4-spec-summary` uses CLOCK_MONOTONIC begin/end. Cold decode is `[305466569829652,305477011270328]` ns; continued decode is `[305477782378175,305481553688890]` ns. These enclose the speculative decode loops, not HTTP setup or prefill. Their durations agree with reported decode durations to a few milliseconds.

The server does not record a monotonic cold-prefill begin. Its inferred start is cold-decode begin minus the results' 127.9129-second prefill duration: 305338656929652 ns. This boundary is approximate (reported duration rounding, first-token/loop transition); prefill interior statistics below discard two seconds at each end. This is sufficient to identify sustained power behavior, not precise per-kernel attribution. Continued prefill is under a second and has no separate reliable 1Hz window.

Counter deltas use only the first and last samples **inside** each window; their intervals are shorter than the full phase. They do not include interpolated boundary values. A one-second filter and sparse samples also smear phase transitions, especially the four-sample continued window. No residency percentages or timer-frequency assumptions are used.

| Window | Samples | Socket median W | GFX median W | Core median W | GFX median MHz | Enforced max median MHz | Busy median % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill interior | 124 | 53.954 | 30.717 | 8.997 | 1988 | 1961 | 99 |
| Cold decode | 11 | 52.233 | 26.302 | 6.674 | 1666 | 1656 | 91 |
| Continued decode | 4 | 52.351 | 26.226 | 6.958 | 1703.5 | 1757 | 90.5 |

| Window | Sample delta interval s | SPL ticks | FPPT ticks | SPPT ticks |
|---|---:|---:|---:|---:|
| Prefill interior | 123.171 | 73821 | 122101 | 91421 |
| Cold decode | 10.022 | 4028 | 9306 | 3603 |
| Continued decode | 3.003 | 666 | 2819 | 878 |

Every listed phase has zero PROCHOT and zero core/GFX/SOC thermal deltas. Prefill interior GFX temperature median/max is 40.25/43.00 C; cold decode 42.12/43.00 C; continued 42.12/42.62 C. Across the entire capture, SPL/FPPT/SPPT grew 81387/141734/98836 ticks, all thermal and PROCHOT unchanged.

Power limiting is active during both sustained prefill and normal decode; it is not confined to the synthetic probe or loading. The socket rail sits near 54 W in prefill and 52 W in decode while the enforced GFX maximum is materially below the nominal 3000 MHz. This supports investigating supported platform power policy. It does not independently prove a numeric configured PPT, identify its BIOS source, equate socket power with whole-system consumption, or quantify a speedup from a policy change. Decode acceptance and workload differ between phases, so neither their throughput nor clocks isolate an arena performance effect.
