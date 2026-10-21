"""Official V4.1 tokenizer and Engram metadata for server-owned preparation.

Hash and normalization construction follows DeepSeek's MIT-licensed inference
code, adapted from kyuz0/ds4 gguf-tools/deepseek41_metadata.py (see NOTICE).
Dependencies are only needed during first-time checkpoint preparation.
"""
import json
from pathlib import Path

def compressed_token_map(tokenizer):
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel), normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    unique, result = {}, []
    for token_id in range(tokenizer.get_vocab_size(with_added_tokens=True)):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.id_to_token(token_id)
        else:
            key = normalizer.normalize_str(text) or text
        result.append(unique.setdefault(key, len(unique)))
    return result, len(unique)


def engram_layout(config, tokenizer):
    import numpy as np
    from sympy import nextprime

    token_map, vocab_size = compressed_token_map(tokenizer)
    if vocab_size != config["engram_compressed_vocab_size"]:
        raise ValueError(f"Engram vocabulary mismatch: {vocab_size}")
    if len(token_map) != config["vocab_size"]:
        raise ValueError("Engram requires every released tokenizer ID")
    layers = config["engram_layer_ids"]
    if len(layers) != 2 or config["engram_max_ngram_size"] != 4 or \
            config["engram_n_heads"] != 8 or config["engram_head_dim"] != 256:
        raise ValueError("unsupported Engram shape")
    seen, primes, multipliers = set(), [], []
    bound = (np.iinfo(np.int64).max // vocab_size) // 2
    for layer in layers:
        row = []
        for _ in range(config["engram_max_ngram_size"] - 1):
            current = config["engram_vocab_size"] - 1
            for _ in range(config["engram_n_heads"]):
                current = int(nextprime(current))
                while current in seen:
                    current = int(nextprime(current))
                seen.add(current)
                row.append(current)
        primes.append(row)
        rng = np.random.default_rng(10007 * layer)
        multipliers.append((rng.integers(0, bound, size=4, dtype=np.int64) * 2 + 1).tolist())
    if [sum(row) for row in primes] != config["engram_num_embeddings"]:
        raise ValueError("Engram table size differs from hash bucket layout")
    return dict(token_map=token_map, compressed_vocab_size=vocab_size,
                pad_id=token_map[config["engram_pad_token_id"]],
                rows=config["engram_num_embeddings"], layers=layers,
                primes=primes, multipliers=multipliers)



def build_metadata(root: Path, identity: str) -> dict:
    from tokenizers import Tokenizer
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("expected official DeepSeek V4.1 checkpoint")
    text = config["text_config"]
    tok = json.loads((root / "tokenizer.json").read_text())
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    layout = engram_layout(text, tokenizer)
    special = {t["id"] for t in tok["added_tokens"] if t["special"]}
    prefix = "deepseek41."
    metadata = {
        "general.architecture": "deepseek41",
        "general.name": "DeepSeek V4.1 Flash adaptive baseline",
        "general.alignment": 16384,
        "general.source.identity": identity,
        prefix + "config": json.dumps(config, sort_keys=True, separators=(",", ":")),
        prefix + "engram.encoding": "e4m3_e8m0_32_row264",
        prefix + "engram.layer_ids": layout["layers"],
        prefix + "engram.rows": layout["rows"],
        prefix + "engram.compressed_vocab_size": layout["compressed_vocab_size"],
        prefix + "engram.pad_id": layout["pad_id"],
        prefix + "engram.token_map": layout["token_map"],
        prefix + "engram.primes": sum(layout["primes"], []),
        prefix + "engram.multipliers": sum(layout["multipliers"], []),
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "joyai-llm",
        "tokenizer.ggml.tokens": [tokenizer.id_to_token(i) for i in range(text["vocab_size"])],
        "tokenizer.ggml.token_type": [3 if i in special else 1
                                      for i in range(text["vocab_size"])],
        "tokenizer.ggml.merges": [" ".join(p) if isinstance(p, list) else p for p in tok["model"]["merges"]],
        "tokenizer.ggml.bos_token_id": config["bos_token_id"],
        "tokenizer.ggml.eos_token_id": config["eos_token_id"],
        "tokenizer.ggml.add_bos_token": True, "tokenizer.ggml.add_eos_token": False,
    }
    if any(token is None for token in metadata["tokenizer.ggml.tokens"]):
        raise ValueError("tokenizer contains missing IDs")
    for key, value in text.items():
        if key == "rope_scaling":
            for setting, number in value.items():
                if isinstance(number, (int, float)):
                    metadata[prefix + key + "." + setting] = number
        elif isinstance(value, (int, float, bool, str)) or key in (
            "compress_ratios", "kv_source_layer_ids", "index_source_layer_ids"):
            metadata[prefix + key] = value
    return metadata
