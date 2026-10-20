# Practical generated-answer screen

Twelve small tasks exercise arithmetic, JSON extraction, absent-information
handling, ordering, constrained reasoning and stable known facts. Answers are
checked against explicit task constraints, by parsed JSON value and type. JSON
key order, whitespace and equivalent numeric spellings do not affect results.
The screen uses neither token agreement nor an LLM judge. There is no overall
acceptance cutoff: inspect the individual failures and raw answers.

This is a small smoke screen, not a comprehensive capability, calibration,
long-context, language or safety evaluation. Passing it does not validate the
learned quantization globally. It complements the source-bound logit screen and
numerical kernel oracles; these tasks were not selected from actual user data.

## Manual execution

Nothing starts a model, container or web server. Against an already running
OpenAI-style HTTP chat endpoint:

```sh
python3 quality/practical/screen.py \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model ds41-native \
  --identity /path/to/run-identity.json \
  --output records/practical-quality-native.json
```

The identity file is caller-declared JSON, for example:

```json
{
  "checkpoint": "DeepSeek-V4.1-Flash-1017",
  "official_source_identity": "FILL_VERIFIED_SOURCE_INDEX_SHA256",
  "baseline_gguf_identity": "FILL_VERIFIED_HASH_OR_EXPLICIT_DESCRIPTOR_SCOPE",
  "runtime_commit": "FILL_COMMIT",
  "loaded_binary_identity": "FILL_HASH_OR_BUILD_ID",
  "quantization": "FILL_ACTUAL_CANONICAL_AND_PREFERRED_ROSTER_ID",
  "mtp": "FILL_ENABLED_AND_DRAFT_IDENTITY",
  "runtime_options": {},
  "quality_state": "FILL_CONFIRMED_ROSTER_OR_CANONICAL"
}
```

The tool records this declaration and its artifact hash; it does not independently
verify a server checkpoint through the model's name. The response model name is
recorded separately. Do not label a path or publication count a full content hash.
Run the same source dataset against each configuration, and retain runtime,
precision, speculative-decoding and chat-template settings with each report.
Temperature is explicitly zero; this does not guarantee deterministic kernels.
The script requests at most96 output tokens per task, non-streaming. Configure
the server's intended short-answer/thinking behavior explicitly and record it;
the tool does not silently change engine-specific reasoning controls.

Completed reports save the exact dataset SHA256 (including answer constraints),
evaluator SHA256, request content+hash, raw HTTP response, generated answer,
finish reason, reported usage and wall time for each task. Wall time covers the
whole request, not isolated decode/prefill TPS or TTFT. The report cannot overwrite
prior evidence. A `.partial.jsonl` journal is fsynced after each completed case,
so interruptions preserve answers already collected. Keep it with the final
report; an unfinished journal is not a completed score.

Statuses are explicit:

- `passed`: all stated semantic constraints and the requested JSON structure hold.
- `failed`: a completed text answer violates a constraint or is ambiguous/invalid
  JSON (including duplicate keys, nonfinite values or unwanted prose).
- `unscored`: missing text, HTTP/protocol failure, missing reference answer, or
  output limit reached. Inspect truncation and transport problems separately;
  neither counts as a correct answer or a demonstrated wrong factual answer.

## Saved official-answer comparison

Pass an earlier report directly via `--reference`, or supply this compact format:

```json
{
  "dataset_sha256": "SHA256_OF_THE_EXACT_CASES_JSON_FILE",
  "identity": {"checkpoint": "OFFICIAL_REFERENCE_CHECKPOINT", "source": "VERIFIED_ID"},
  "cases": [
    {"id": "integer_arithmetic", "answer": "{\"boxes\":160}"}
  ]
}
```

```sh
python3 quality/practical/screen.py --model ds41-native \
  --identity /path/to/native-identity.json \
  --reference /path/to/saved-official-answers.json \
  --output records/practical-quality-native-vs-official.json
```

The adapter requires the same dataset hash and unique known case IDs. It scores
the official answers using the same independent task constraints. Official text
is not an answer key: an official wrong answer fails, an absent one is unscored,
and wording agreement is not measured. Reference identity remains caller-declared.
This adapter does not generate official answers or download/reference a model.

## CPU checks

```sh
python3 quality/practical/check_screen.py
sha256sum quality/practical/cases.json
```

The tests cover all12 expected answers, semantic numeric equivalence, strict
boolean/type distinctions, JSON ambiguity, an independently enumerated
unsatisfiable color puzzle, mocked HTTP evidence capture, and incorrect/missing
saved official answers. No actual model or GPU is run. A future broader dataset
should include more realistic writing/coding/long-context tasks with separate
rubrics; do not represent these12 short tasks as that evaluation.
