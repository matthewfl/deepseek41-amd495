# Publication readiness — 2 December 2026

The repository was checked as a standalone checkout before publication to
`https://github.com/matthewfl/deepseek41-amd495`. The supported entry point is
`scripts/serve.sh`; there is no required sibling engine or quantizer checkout.
This pass changes documentation and download-directory exclusions, not inference
code or the live service.

## Checks performed

A fresh `git clone --no-local` of source revision `4dc51154` was made outside the
working repository. It contained no local configuration, models, prepared state,
virtual environment or build products. The host used ROCm 10.1.0 and Python
3.14.10; the older serving measurements used ROCm 7.2.4. From that checkout:

| Check | Result |
| --- | --- |
| `scripts/check.sh` | All 150 CPU CTest targets passed. |
| `scripts/build.sh` | Full native HIP server and checkpoint converter built successfully. |
| Native executables | `--help` works; `ldd` reports no unresolved libraries. |
| New virtual environment | Pinned NumPy 2.5.4, tokenizers 0.23.3 and SymPy 1.14.0 installed and imported. |
| Configuration examples | Image-enabled example and documented text-only TOML pass launcher schema validation. |
| Entry-point scripts | Shell syntax checks pass. |
| Public documentation links | Local file targets from the README, setup, systemd and documentation index exist in the tracked tree. |
| Vendored code | No Git submodules or external source checkouts are required. Project license and third-party notices are retained. |
| Download exclusions | `models/`, generated state, local configuration and build directories are ignored. No downloaded checkpoint shards or model GGUFs are tracked. |
| Basic credential-pattern scan | No private-key, GitHub-token, HF-token or OpenAI-style secret matches in the tracked tree. |
| Publication history size | Largest blob reachable from master is about 5.7 MB; no model-sized history blobs were found. |

The official Hugging Face API reported
`deepseek-ai/DeepSeek-V4.1-Flash-1017` as public and ungated, with repository SHA
`08c8657f02291e11b6f6b63e0e16014f8e748518`. The installed CLI supports the documented
`hf download --local-dir` and `--revision` options. This check queried metadata;
it did not redownload the roughly 510 GB checkpoint.

Raw local logs are under `state/publication-readiness-20261202/`, outside Git.
The fresh build validates source completeness and dependencies on this host; it
does not requalify inference, model quality, other distributions or other GPUs.
Existing measured serving evidence remains linked from the README. No model was
loaded or live service restarted during this pass.

## Public description and remaining publication step

The README leads with the adaptive expert policy, memory budget, disk-backed
Engram and server-owned preparation, followed by a complete clone/download/build/
launch workflow. It distinguishes native checkpoint FP4 from added low-bit
expert compression and explicitly avoids an unsupported “mostly unquantized”
claim. Actual routing fractions and benchmark/configuration differences are
reported rather than implied by a model alias.

The public clone URL has been set in the documentation. Uploading the reviewed
source to that GitHub repository remains a separate publication action; this
pass does not push, create a release, or change the existing Git remote.
