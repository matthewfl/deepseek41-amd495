# DeepSeek V4.1 adaptive runtime

Experimental implementation of the [adaptive runtime plan](docs/ADAPTIVE_RUNTIME_PLAN.md) for the AMD 495. Preserve official BF16/FP8/FP4 encodings, stream Engram from NVMe, and use native MTP with a dynamically sized expert cache. The intended server supports live expert promotion, server-owned idle requantization, multiple streams and an OpenAI-compatible HTTP API.

Implementation is in progress. This repository is not yet a token-serving model runtime. The qualified Lucebox baseline remains in `/home/llm-server/llm-lab` and is unchanged.

See [implementation status](docs/IMPLEMENTATION_STATUS.md) for requirements, evidence and outstanding work. Build/test commands and source-catalog usage are added with their implementation.
