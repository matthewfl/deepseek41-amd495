# Model disk cleanup — 10 November 2026

Recovered **1.853 TiB** by removing obsolete model downloads and superseded
converted checkpoints. `df -h` changed from 97% used / 136 GB available to 41%
used / about 2.0 TB available (the command displays binary-scaled units).

## Kept

- `~/llm-lab/models/halogen-qwen38-flash-next`: 111.23 GiB, including v2 checkpoint,
  disk-backed n-gram tables, MTP and tokenizer. `~/halogen-flash.sh` mounts this
  directory with `halogen-flash-server:0.18.7`; the older lab launcher uses the
  same files with 0.18.1. Both container images were retained.
- `~/llm-lab/models/DeepSeek-V4.1-Flash-1017`: 475.27 GiB official checkpoint.
  The active native expert index references this directory's safetensors only.
- All `~/ds41-adaptive-runtime/state`: prepared compact target, native MTP,
  BF16 image encoder, checkpoint catalog and learned expert artifacts. The
  prepared target is self-contained, including its Engram data; it has no
  symlink dependency on the deleted bootstrap or Lucebox GGUFs.
- Source checkouts, Git archives, benchmark results, profiles, logs, Python
  environments and compiled-kernel caches. These were not part of this cleanup.

The inventory records retained model files' sizes, inodes and modification times;
all were unchanged after deletion. The Halogen pinned download inventory and an
offline container read-only model mount check passed. DS41's public preparation
path reused and validated its cached target, draft and vision artifacts.

## Removed model entries

Paths below are relative to `~/llm-lab/models`. Sizes are pre-deletion allocated
space per entry; actual filesystem free-space change above is the aggregate
measurement. Historical launch profiles that use these models now require a
fresh download. In particular, the lab Halogen `--gguf` comparison mode no longer
has its Q4 GGUF; the retained default HGN launch does not need it.

| Entry | Allocated GiB |
| --- | ---: |
| `DeepSeek-V4.1-Flash-1017-DSpark-Q2_K-Q4_K.gguf` | 4.58 |
| `DeepSeek-V4.1-Flash-1017-DSpark-native-values.gguf` | 7.91 |
| `DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf` | 340.60 |
| `DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf.original-order.partial` | 9.35 |
| `DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf.original-order.partial.json` | 0.00 |
| `DeepSeek-V4.1-Flash-Q2_K` | 246.35 |
| `Lucebox-DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF` | 356.42 |
| `Qwen3.8-27B-BF16` | 51.77 |
| `Qwen3.8-27B-FP8` | 28.77 |
| `Qwen3.8-27B-ROCmFPX` | 78.34 |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | 15.33 |
| `Qwen3.8-Flash-Next-AWQ-INT4-FP8PLE` | 127.72 |
| `UD-IQ4_XS` | 146.05 |
| `UD-Q3_K_XL` | 13.95 |
| `UD-Q4_K_XL` | 248.13 |
| `amd495-native-mtp` | 3.85 |
| `flm` | 16.83 |
| `gufo-dense27` | 17.42 |
| `gufo-flash` | 2.60 |
| `halogen-qwen38-27b` | 33.42 |
| `hipengine-flash` | 3.85 |
| `hipengine-flash-compatible` | 3.85 |
| `hipengine-flash-legacy` | 3.85 |
| `hipengine-flash-target` | 0.00 |
| `magnitude-dense27-draft` | 1.92 |
| `ollama` | 15.33 |
| `onnx-kernel-plan` | 1.50 |
| `qwen27-pure-q4k` | 14.94 |
| `selected-dense-q4` | 102.72 |

## Audit records

Exact file inventory, deletion receipts, retained-file metadata and filesystem
measurements are in `~/.cache/disk-cleanup-2026-11-10/`. No model payloads were
moved to a hidden trash directory. The deleted downloads are recoverable by
redownloading/reconverting from their recorded historical profiles, not through
Git.

After deletion, the user service completed a real model startup, answered an
HTTP request correctly, and stopped cleanly. See [service usage](systemd.md).
