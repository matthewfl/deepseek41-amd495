# Actual checkpoint architecture metadata for PREP qualification

Read-only GGUF metadata extraction; no tensor payload mapping/loading or GPU operation. `bench/extract_prep_checkpoint_metadata.py --output OUTPUT` reproduces the receipt from the existing descriptor's model path. Only5,763,481 header/metadata bytes are hashed; the366.680GB model is not hashed or read in full. Tokenizer and Engram mappings are excluded from the saved architecture fields.

All common fields match the earlier descriptor receipt. This fuller metadata also records RMS epsilon, HC epsilon/iterations and RoPE/Yarn parameters needed to avoid inheriting unrelated test defaults. Layers8/9 have ratio2; index top-k512,64 attention heads,512 head dimension and40 declared layers are confirmed. These are metadata facts, not an inference-quality or throughput measurement. The isolated PREP fixture's six-expert registry remains an intentional scoped difference from the actual384 experts, because no FFN executes.
