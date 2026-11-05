# Canonical-arena 2048-row four-stream screen

Four fresh 16,384-token prompts completed in 147.874 seconds: **443.188 aggregate TPS**. One four-member cohort selected 2048 rows/member. Full configured capacity remains 401408 tokens and four slots. Zero cached prompt tokens, expert demand waits and process swap. Balanced/current chassis mode unchanged. Native launcher and controller exited zero.

This is a short serving diagnostic, **not four-by-128K qualification**. Relative to the earlier unprofiled 1024-row PAD8 screen (408.749 TPS), throughput is 8.43% higher. Multiple intervening changes prevent attributing that difference solely to chunk size. The target1600 TPS remains unachieved; it is 3.61 times this short-screen rate.

Runtime frozen from deaa130 (snapshot receipt includes hashes), with endpoint checkpoint preflight corrected. Post-load available memory was 27,877,511,168 bytes; ordinary full-capacity fallback and 8GiB host guard remained admitted. Actual concrete preflight selected2048, cap2,617,647,104 bytes, CPU687.277ms. No fallback observed.

Raw run: `/home/llm-server/ds41-benchmarks/prefill1600/cohort2048-canonical-screen-v2`. Next bounded test qualifies the already implemented two-pass attention at2048, including larger scratch through the actual central planner; no1600 claim follows from component timing.
