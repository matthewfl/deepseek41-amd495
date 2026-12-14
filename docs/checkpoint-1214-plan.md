# Plan for DeepSeek-V4.1-Flash-1214 support

Keep 1017 working with its existing configuration and add 1214 as a second checkpoint for the same runtime. Select one checkpoint per server process using the existing `model.checkpoint` path. Give each checkpoint its own prepared state and KV cache so switching back to 1017 preserves its current artifacts and conversations.

The December 14, 2026 review began with repository metadata. The full 1214 checkpoint is now downloaded at the pinned revision below. A local comparison of both releases confirmed matching shapes and dtypes for all 96,085 indexed tensors.

The runtime has a dedicated [1214 configuration](../config/example-1214.toml), accepts the 1214 vision projector, and validates imported expert catalogs against the selected checkpoint. The official target, draft and vision files have been prepared and 1214 serves text. Literal control-token boundaries and image-bearing tool results still need reference parity checks.

## Initial benchmark results

The AMD495 ran both releases using the same `c83d98eb` server build and Balanced power mode. Each started with an empty expert sidecar directory and used MTP, 2,048-token prefill chunks, a 73,728-token context limit, and two configured slots with one active request. Disk prefix caching was disabled. Each pair used matching prompts and each sample had zero cached prefix tokens and produced 64 output tokens. The 64K request followed the 8K request, so runtime expert adaptation could carry forward within each release's process.

| Prompt | Checkpoint | Prefill TPS | Decode TPS | Time to first token | Draft acceptance | Native FP4 routes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1017 | 343.4 | 14.1 | 23.86 s | 55.6% | 9.7% |
| 8,192 | 1214 | 345.0 | 16.0 | 23.75 s | 78.0% | 9.2% |
| 65,536 | 1017 | 446.6 | 7.8 | 146.76 s | 65.2% | 54.2% |
| 65,536 | 1214 | 435.8 | 11.0 | 150.41 s | 66.7% | 55.8% |

Prefill was within 2.5% at both lengths. The 64K speculative loops each took about 5.8 seconds, with 33 verification rounds and 30 accepted drafts. The 1017 request spent about 2.55 seconds waiting for workspace owners to release before decode could proceed, versus 0.15 seconds on 1214. The API's reported decode interval includes that delay. One prompt at each length gives an initial comparison, with further repetitions needed to estimate sustained decode throughput or a checkpoint-specific speed difference.

Native FP4 percentages use changes in the committed routing counters over each request. Baseline expert demand-wait counters recorded zero waits in all four samples. The raw summaries, request records, logs and metrics snapshots live under `state/1214` on the benchmark machine.

Both checkpoints passed streamed text and reasoning, a tool call and its continuation, and a solid red PNG on the fixed build with fresh servers. The 1214 tool request reproduced the original 349-token prefix checkpoint and successfully finished the short tail after it. The fix lets Engram apply validate and use the private workspace budget for that tail.

Both fixed-build server processes hit the five-minute timeout on an image request immediately after the 64K text benchmark. The runtime logged vision workspace planning and expert demotions during the wait. Image admission after long text remains a performance limitation. The passing image check used a short request on a separate process without a preceding long prefill.

## What changed upstream

DeepSeek positions 1214 as an upgrade for coding and long-running agent tasks. Its model card reports Terminal-Bench 4.1 scores of 61.1 versus 39.2 for 1017 and OSWorld V2.1 scores of 83.3 versus 74.9. It also reports fewer sequential tool-call round trips through parallel tool calling. These are DeepSeek's results using its evaluation setup. Our compact expert tiers and tool client need their own checks. [Official 1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/README.md).

| Metadata checked | Result | Implication |
| --- | --- | --- |
| Model, tokenizer and generation configuration | JSON content matches. The Hub file metadata also matches for `tokenizer.json`. | Start with the existing model architecture, tokenizer vocabulary, and hardware profile. |
| Weight index | Both list 96,085 tensor names and 510,286,023,000 payload bytes. The name set is identical, and 256 tensor entries moved to different shards. | Build a new catalog from the 1214 index. Validate actual shapes and dtypes from safetensors headers before relying on the current converter. |
| Weight shard files | Both have 48 shards. Every 1214 shard has a different Hub file identity from its 1017 counterpart. | Download the complete 1214 source and build its own target, draft, vision and expert artifacts. |
| Chat and image prompt code | The template preserves structured tool results with image blocks. The reference encoder tracks which spans are template control tokens and which are literal text. Image prompt handling now uses this distinction. | Test token IDs and tool/image round trips against the 1214 reference, even though the tokenizer files match. |

Sources are the pinned [1017 checkpoint files](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) and [1214 checkpoint files](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). Relevant upstream code is in the [chat template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/chat_template.jinja), [reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/encoding/encoding.py), and [image processor](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/image_processor.py).

## Changes to make

1. **Select the model by path and keep its state separate.** Add a documented 1214 configuration alongside the current 1017 configuration. Use a separate `adaptive.state` and its default KV subdirectory. Keep the API model name `ds41` so existing clients can switch configurations without editing their requests. Log the resolved checkpoint identity at startup. If a protocol choice is needed internally, carry it in validated checkpoint metadata. The local folder name and hardware geometry are insufficient to distinguish these releases. Check that an explicit prepared artifact from the wrong release is rejected and that restarting with 1017 recovers its own prefixes.
2. **Validate source compatibility before conversion.** Compare tensor names, shapes, dtypes, and scale pairing from the 1214 headers against the existing converter and 1017 source. Include routed experts, shared weights, Engram, MTP, vision and image router biases. The current preparation code already binds its artifacts to source fingerprints and reads shard locations from the index. Reuse that mechanism and cover a 1214 tensor whose shard assignment changed. Build the compact baseline and load native FP4 upgrades from 1214. Start with fresh promotion, quality and rollback state scoped to 1214. Matching model dimensions alone do not qualify reusing any learned expert state.
3. **Qualify the chat protocol independently of the weight loader.** Compare the current C++ rendering, tokenization and tool parser against the pinned 1214 encoder. Use golden token IDs for ordinary text, reasoning, multiple calls in one assistant turn, tool results correlated by call ID, and continuation after those results. Include literal control-token spellings in message content and actual structured image blocks. Check streamed and nonstreamed output. The current prompt preparer tokenizes a rendered string, so the review needs to establish whether it preserves the boundaries the new reference carries explicitly. Change shared code where both checkpoints can use the same behavior and keep a version-specific path only where fixtures show an intentional difference. Switching to a different serving toolkit is unnecessary for the first pass.
4. **Remove the 1017-only vision label check without weakening validation.** The exporter sets vision checkpoint metadata using the source directory name. The native loader currently expects the literal `DeepSeek-V4.1-Flash-1017`, so a 1214 projector exported under its canonical directory name will hit that check. Use validated release and source identity and verify that the projector belongs with the target. Preserve the existing tensor shape, dtype, image token and layout checks. The unchanged vision configuration suggests the existing preprocessing and kernels can be reused. Check the 1214 image path and mixed text/image tool results against reference token placement, then run a 1017 image regression.

Relevant runtime paths are [launcher configuration](../tools/server.py), [checkpoint preparation and fingerprints](../tools/prepare_checkpoint.py), [prompt preparation](../runtime/src/server/prompt_preparer.cpp), [HTTP cache identity](../runtime/src/server/http_server.cpp), [vision export](../tools/vision_checkpoint.py), and [native vision validation](../runtime/src/deepseek4/deepseek4_vision.cpp).

## Download and configuration when the machine is available

The 1214 source is approximately **510 GB decimal**, and Hugging Face lists it as public and ungated. Use a sibling directory on the same NVMe as the existing source. The last local disk check showed about **1.4 TiB free**, with 1017 already present. The 1214 source plus a working estimate of 375 GB for prepared artifacts would consume about **0.89 TB decimal** before temporary files or cache growth. Recheck free space before starting and keep room for the active workload. The command below pins the exact revision reviewed here.

```sh
cd ~/ds41-adaptive-runtime
.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --local-dir "$HOME/llm-lab/models/DeepSeek-V4.1-Flash-1214"
```

Copy the existing serving configuration to a separate local file and update these fields in their existing sections. Leave `prepared_model` and `hot_index` empty for server-owned preparation. If the copied configuration sets an explicit cache directory, point it inside the new state directory too.

```toml
[model]
checkpoint = "~/llm-lab/models/DeepSeek-V4.1-Flash-1214"
prepared_model = ""
hot_index = ""

[adaptive]
state = "~/ds41-adaptive-runtime/state/1214"
```

After implementation and once the GPU is available, select the new file with `scripts/serve.sh --config <1214-config>`. For rollback, stop that process and launch the existing 1017 configuration. The plan assumes one resident checkpoint at a time on the 192 GB machine.

## Validation order

1. **CPU and metadata first.** Validate the checkpoint header catalog, format and scale invariants, prompt fixtures, and rejection of mixed 1017/1214 artifacts. Reuse the current CPU tests for adaptive expert ownership and cache identity. No GPU is needed for these checks.
2. **Short 1214 text smoke test.** Prepare 1214 in its own state directory when the machine is idle. Verify a short streamed request, a cached continuation, and native FP4 expert publication. Test MTP separately and confirm proposals come from the 1214 draft and pass verification against the 1214 target.
3. **Real tool and image requests.** Use the existing coding-client tests for a file edit and a multi-call turn with tool results returned to the model. Test PNG/JPEG and image-bearing tool results with known image placement. Switch back to 1017 and confirm text, tool calls, vision and existing compatible cache reuse.
4. **Compare performance and quality after compatibility passes.** Start with short requests and a matched 64K pair. Use the same serving configuration and power mode and record TTFT, prefill and decode TPS, native FP4 routing share, expert-load waits, memory use and MTP acceptance. Measure completion and tool-call round trips separately from TPS. Extend to 128K and concurrency after the short tests establish that the paths work. Judge output quality against the same release's reference where available, since different checkpoint weights can legitimately produce different tokens.
