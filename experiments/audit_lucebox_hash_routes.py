"""CPU-only metadata check before assuming DeepSeek has token-hash routing.

Reads GGUF metadata/tensor descriptors and tokenizer assets, never model weights.
The frozen DS4.1 checkpoint has zero hash layers, so no offline expert histogram
can be derived from its input token IDs. Learned-router histograms need a forward.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--prompt", type=Path, required=True)
parser.add_argument("--tokenizer", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
a = parser.parse_args()
if a.output.exists():
    raise SystemExit("Refusing to overwrite audit evidence")
formats = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
with a.model.open("rb") as f:
    before = a.model.stat()

    def integer(fmt):
        size = struct.calcsize(fmt)
        data = f.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        return struct.unpack("<" + fmt, data)[0]

    def string():
        length = integer("Q")
        if length > 64 << 20:
            raise ValueError("unbounded header string")
        data = f.read(length)
        if len(data) != length:
            raise ValueError("truncated header string")
        return data.decode()

    def value(kind, retain=False):
        if kind in formats:
            return integer(formats[kind])
        if kind == 8:
            length = integer("Q")
            if retain:
                return f.read(length).decode()
            f.seek(length, 1)
            return None
        if kind == 9:
            subtype, count = integer("I"), integer("Q")
            if subtype in formats:
                f.seek(count * struct.calcsize(formats[subtype]), 1)
            else:
                for _ in range(count):
                    value(subtype)
            return None
        raise ValueError("unsupported GGUF value type")

    if f.read(4) != b"GGUF":
        raise ValueError("not GGUF")
    version = integer("I")
    tensor_count, metadata_count = integer("Q"), integer("Q")
    metadata = {}
    for _ in range(metadata_count):
        key = string()
        kind = integer("I")
        retain = key == "general.architecture" or any(
            item in key
            for item in (
                "hash_layer_count",
                "expert_count",
                "expert_used_count",
                "n_routed_experts",
                "num_experts_per_tok",
            )
        )
        item = value(kind, retain)
        if retain:
            metadata[key] = item
    tables = []
    for _ in range(tensor_count):
        name = string()
        rank = integer("I")
        if not 1 <= rank <= 4:
            raise ValueError("invalid tensor rank")
        shape = [integer("Q") for _ in range(rank)]
        kind, offset = integer("I"), integer("Q")
        if "tid2eid" in name:
            tables.append(dict(name=name, shape=shape, type=kind, offset=offset))
    header_bytes = f.tell()
    f.seek(0)
    header_sha = hashlib.sha256(f.read(header_bytes)).hexdigest()
    after = a.model.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("GGUF changed during audit")
text = a.prompt.read_text()
tokenizer = Tokenizer.from_file(str(a.tokenizer))
raw = tokenizer.encode(text, add_special_tokens=False).ids
# Exact source-renderer text for a single user/no tools/no thinking turn. Server
# tokenizer behavior still differs; token counts below do NOT claim chat parity.
rendered = "<｜begin▁of▁sentence｜><｜User｜>" + text + "<｜Assistant｜></think>"
minimal = tokenizer.encode(rendered, add_special_tokens=False).ids
arch = metadata.get("general.architecture")
hash_layers = metadata.get(str(arch) + ".hash_layer_count", 0)
report = dict(
    status=(
        "no_hash_routing"
        if hash_layers == 0 and not tables
        else "hash_tables_present_requires_followup"
    ),
    model=str(a.model.resolve()),
    model_bytes=before.st_size,
    header_bytes_read=header_bytes,
    header_sha256=header_sha,
    metadata=metadata,
    effective_hash_layer_count=hash_layers,
    tid2eid_tensors=tables,
    prompt=str(a.prompt.resolve()),
    prompt_sha256=hashlib.sha256(a.prompt.read_bytes()).hexdigest(),
    raw_user_tokens=len(raw),
    minimal_source_wrapper_tokens=len(minimal),
    frozen_reference_http_prefill_tokens=65553,
    tokenization_scope="Official tokenizer CPU only; server observed65553 differs from raw65536/minimalwrapper65540; no exact HTTP template parity claimed",
    histogram="Unavailable: learned expert routes depend on hidden states, not input token IDs; no synthetic histogram substituted",
    scope="metadata/tokenizer only; zero tensor payload bytes, no GPU, no model forward",
)
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
