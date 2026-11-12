# Explicit diverse 64K qualification suite

`tools/qualify_speculation.py --suite diverse64k` selects four fixed fresh contexts in one loaded server process. Without `--suite`, the existing cold 128/continued 64 workload and its gates remain unchanged. The completed qualification audit (archived: `docs/performance/blockwalk-diverse64k-qualified-evidence.md`) records the measured 17/500 result; this document defines the workload and gates.

The preselected categories are systems engineering (the original notebook corpus), code/documentation contract analysis, scientific explanation of lake ecosystems, and practical library planning. Exact corpus and final-task text are fixed in `tools/qualification_suite.py` and persisted in `suite_definition` before any measured request. The corpus is repeated as needed to reach the requested context, not presented as four naturally occurring long documents. Deterministic ` x` padding precedes each meaningful final task.

All four contexts must contain exactly 65536 tokens according to the serving tokenizer and chat template. The existing native count endpoint/fitter constructs the content; final HTTP usage must independently confirm actual_prompt_tokens=65536, prefilled_tokens=65536 and cached_prefix_tokens=0. No local tokenizer approximation, invented token IDs, cache flush or additional cache capacity is used. If exact fitting fails, the suite fails rather than accepting an oversized input.

Each fresh context requests 256 greedy output tokens, giving 255 post-prefill outputs per sequence and 1020 total. Early EOS, partial output, missing/duplicate sequence, invalid timing, or any incomplete/full-prefill check fails qualification; no case is omitted. Each count/fitting operation and each generation request has its own 600-second cap. Startup retains the existing separate 600-second cap; there is no new 600-second whole-suite deadline.

The existing 64-output KV-reuse followup runs immediately after the first systems context, before other fresh contexts can evict that cache. It retains the existing positive cached-prefix/completeness check, is reported separately, and contributes nothing to the four-sequence rates. Later fresh contexts use ordinary LRU behavior.

## Rates and gates

The main decode rate is the pooled aggregate:

`sum(committed_output_tokens −1) / sum(native decode_s) =1020 / sum(four decode_s)`.

The first token of each request comes from prefill and is excluded. The arithmetic mean of four individual decode rates is reported separately. No individual decode floor is imposed. The decode gate compares only the pooled aggregate with the requested threshold (default 17 TPS).

Aggregate prefill is `262144 / sum(four native prefill_s)`. Both that aggregate and **each** individual fresh prefill rate must meet the requested threshold (default 500 TPS). `min_prefill_tokens_per_s`, arithmetic mean prefill rate, individual timing/rates and all four request records are retained. This avoids weakening the prefill requirement while averaging decode across distinct sequences.

All existing strict-greedy, normal-owner, shutdown, replay, draft-block and headline-eligibility checks remain. Fixed suite prompts cannot be combined with --prompt-file or profiling/capture options. Diagnostic/frozen configurations remain ineligible through the existing gates. Explicit qualification environment controls still apply after ServerConfig sanitization.

Reproduction appends `--suite diverse64k` to the reviewed candidate qualifier command; all other launch settings must be fixed and recorded before the run. The suite remains sequential on one model load. CPU tests cover pooled versus arithmetic means, excluded followup, exact fixed sample counts, fail-closed cache/completeness/EOS handling, native count fitting and aggregate-prefill-pass/individual-prefill-fail behavior.
