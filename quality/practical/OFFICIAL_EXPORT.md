# Official released-encoding generated answers

`export_official.py` exports answers for the same12 practical tasks using existing
`ds41_model.TargetRuntime`, released FP4/FP8/BF16 weights and its reference math.
It adds no expert quantization, MTP or speed candidate. The released checkpoint
is already mixed precision; this is not an unavailable all-BF16 original model.
Answers are independently evaluated against task constraints, never token
agreement and never treating an official response as an answer key.

## Prompt audit before GPU execution

The default command only prepares CPU metadata. It runs a small CPU helper built
from the actual native `chat_template.cpp` and `tokenizer.cpp`, reads GGUF metadata
without loading tensors, and compares its rendered UTF8 text AND token IDs with
the official `encoding/encoding.py` and local HF tokenizer. Any mismatch rejects
preparation. It supports only actual `deepseek41`, built-in renderer,
thinking-off/no-tools, one system and one user message.

Native source audit:

- `chat_template.cpp`, `DEEPSEEK41` branch, emits explicit BOS, System, User and
  Assistant role markers, with `</think>` opening the direct-answer continuation.
- `http_server.cpp::apply_request_reasoning` defaults DeepSeek thinking off;
  `render_messages_to_text` selects the built-in renderer only when no custom
  Jinja template is configured. Thinking/template overrides are outside this audit.
- `render_and_tokenize_request` calls `Tokenizer.encode(rendered_prompt)` without
  injecting another BOS. The reference calls official
  `encode_messages(..., thinking_mode='chat', add_default_bos_token=True)`, then
  `HF.encode(rendered, add_special_tokens=False)`; adding special tokens again
  would invalidate the comparison.

This proves the audited native code/tokenizer path matches, not that an arbitrary
live HTTP server has no custom templates or request rewriting. Record that server
configuration and use the same dataset/system message. Do not label plain raw
user-token prompts equivalent to these chat prompts.

Build the CPU helper against an existing GGML base library:

```sh
quality/practical/build_native_prompt_audit.sh \
  /home/llm-server/ds41-lucebox-serving \
  /home/llm-server/ds41-lucebox-decode/adaptive/build-async/deps/llama.cpp/ggml/src \
  /home/llm-server/ds41-lucebox-serving/adaptive/build-adaptive-qualification/_deps/json-src/include \
  /tmp/ds41-native-prompt-audit
```

Prepare a new source-bound artifact (CPU tokenization; no TargetRuntime or GPU
execution). Use the existing Python dependency wrapper; a direct venv Python
without its LD_LIBRARY_PATH can fail loading `libmpi_cxx.so.40`:

```sh
DS41_DEBUGGER=none /home/llm-server/ds41-adaptive-runtime/scripts/native-python.sh \
  quality/practical/export_official.py \
  --prepared /path/to/new-prompt-audit.json \
  --catalog /home/llm-server/ds41-adaptive-runtime/cache/official-1017.sqlite \
  --runtime-root /home/llm-server/ds41-adaptive-runtime \
  --native-helper /tmp/ds41-native-prompt-audit \
  --native-root /home/llm-server/ds41-lucebox-serving \
  --native-gguf /home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf
```

Preparation refuses to overwrite an audit. The artifact records exact rendered
prompts, prompt IDs and hashes; dataset SHA256; source index/catalog identity;
official encoder/model/config/tokenizer hashes; actual native helper binary and
source hashes; all reference runtime Python sources and its native library hash.
The native GGUF path/size is explicitly a descriptor, not a full weight hash.
Worker startup rechecks source inputs and runtime tokenizer before inference.

The actual CPU audit on this host matched all12 prompt strings and token lists,
with44–82 input tokens, native/reference EOS ID1, and source index
`0ad87da003e8cce38b28875ab46e2b0a4ebdc8faf521efcf2cda550360474ef6`.
This does not assert reference answers have yet been generated.

## Explicit GPU execution only

After the native server is stopped and the GPU is available:

```sh
DS41_DEBUGGER=none /home/llm-server/ds41-adaptive-runtime/scripts/native-python.sh \
  quality/practical/export_official.py --run-gpu \
  --prepared /path/to/new-prompt-audit.json \
  --output records/official-practical-answers
```

The outer wrapper uses `none` because the exporter itself defaults each child to
lazy-symbol GDB. It takes one nonblocking shared `suite.lock` across the export;
it fails immediately if another server/test owns the GPU. Children inherit and
verify the same file lease, preventing a killed parent from silently releasing a
lease while a child still uses the GPU. Normal cancellation terminates the whole
GDB/inferior process group. There is no service start, package installation or
automatic scheduling.

Each task is a fresh isolated runtime process. This costs repeated initialization,
but reliably discards a timed-out/failed target context. The supervisor caps each
case at600seconds INCLUDING runtime construction and cleanup, sends TERM then
KILL after at most5seconds grace, and records an unscored deadline if necessary.
There is no unbounded benchmark or expectation that an eager reference is fast.
The complete12case worst-case budget is about2hours plus teardown grace; actual
short answers can finish sooner. The default expert cache cap is96GiB; changing
it changes the resumable run identity. We have not yet measured export wall time.

At most96 generated decisions are requested per task. A native/reference EOS
decision is retained in `sampled_token_ids` and terminates immediately; EOS is
excluded from decoded answer/generated-text tokens. There are no post-EOS
forwards. A length-limited or failed case is unscored, even if its partial text
looks plausible. Partial tokens, text, timings and logs remain available.

Each token atomically updates a `.partial.json`; completed cases are independently
scored and stored separately. `answers.json` is updated after every case and can
be passed directly to `screen.py --reference`. Re-running the same command skips
completed cases and restarts an interrupted case from its original prompt, not
from unqualified restored KV state. Audit/config drift rejects resume. Prior
partial attempts are archived. `--retry-unscored` explicitly retries only unscored
cases and archives their prior final/partial artifacts; scored wrong answers are
not silently retried or selected away.

A case that finishes an answer but then fails cleanup is conservatively unscored,
with its text retained as `partial_answer`. Saved reference comparison likewise
keeps truncated/deadline/runtime-error results unscored instead of treating a
parseable prefix as a completed official answer.

## CPU validation and remaining gates

```sh
python3 quality/practical/check_official_export.py
python3 quality/practical/check_screen.py
```

Tests use mock generation/tokenizers and a CPU child, never a model/server/GPU.
They cover exact prompt/token mismatch rejection, greedy-continuation positions,
EOS/96token caps, per-case hard process deadlines, atomic progress, actual lazy
GDB syntax/inherited lease/process group, resume and changed identity rejection.
The actual native CPU helper also compiles and the12case prompt audit passes.

Actual GPU generation, teardown behavior under a real stuck HIP kernel, generated
answer quality and total export timing remain unqualified until an explicitly
coordinated GPU run. Result artifacts are evaluation evidence, not durable serving
approval or a guarantee that these12 tasks cover general model quality.
