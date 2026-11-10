"""Lossless, streaming official V4.1 vision GGUF export (no Torch dependency)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct

RECIPE = "ds41-vision-bf16-v1"
PREFIX = "deepseek4.vision."


def tensor_shapes(config: dict) -> dict[str, list[int]]:
    v, text = config["vision_config"], config["text_config"]
    d, inter, language = v["hidden_size"], v["intermediate_size"], text["hidden_size"]
    patch, ratio = v["patch_size"], v["downsample_ratio"]
    dimensions = [d, inter, language, patch, ratio, v["num_hidden_layers"], v["num_attention_heads"]]
    if any(type(x) is not int or x <= 0 for x in dimensions) or d % v["num_attention_heads"]:
        raise ValueError("invalid vision dimensions")
    result = {"vision.patch_embed.proj.weight": [d, 3 * patch * patch],
              "vision.patch_embed.proj.bias": [d], "vision.norm.weight": [d],
              "aligner.w1.weight": [language, d * ratio * ratio],
              "aligner.w1.bias": [language], "aligner.w2.weight": [language, language],
              "aligner.w2.bias": [language]}
    result.update({name: [language] for name in ("image_start", "image_end", "image_newline")})
    for i in range(v["num_hidden_layers"]):
        p = f"vision.blocks.{i}."
        result.update({p + "norm1.weight": [d], p + "norm2.weight": [d],
                       p + "attn.wqkv.weight": [3*d, d], p + "attn.wqkv.bias": [3*d],
                       p + "attn.wo.weight": [d, d], p + "attn.wo.bias": [d],
                       p + "mlp.w1.weight": [2*inter, d], p + "mlp.w2.weight": [d, inter]})
    return result


def metadata(config: dict, checkpoint_name: str) -> dict:
    v, text = config["vision_config"], config["text_config"]
    tensor_shapes(config)
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("vision export requires an official V4.1 checkpoint")
    integers = {"schema_version": 2, "block_count": v["num_hidden_layers"],
                "embedding_length": v["hidden_size"], "attention.head_count": v["num_attention_heads"],
                "attention.head_dimension": v["hidden_size"] // v["num_attention_heads"],
                "feed_forward_length": v["intermediate_size"], "patch_size": v["patch_size"],
                "downsample_ratio": v["downsample_ratio"],
                "aligner_input_length": v["hidden_size"] * v["downsample_ratio"]**2,
                "language_embedding_length": text["hidden_size"], "vocabulary_size": text["vocab_size"],
                "image.max_tokens": v["max_image_tokens"], "image.min_pixels": v["min_pixels"],
                "image.layout_version": 2, "image.compression_alignment": 1,
                "image.sentinel_type_count": 4, "image.token_id": config["image_token_id"]}
    if any(type(n) is not int or not 0 <= n < 2**32 for n in integers.values()):
        raise ValueError("invalid vision integer metadata")
    if not integers["image.token_id"] < text["vocab_size"]:
        raise ValueError("image token outside vocabulary")
    values = {PREFIX+k: n for k, n in integers.items()}
    values.update({PREFIX+k: n for k, n in {
        "rope.freq_base": float(v["rope_theta"]), "attention.layer_norm_rms_epsilon": 1e-6,
        "image.max_aspect_ratio": float(v.get("max_wh_ratio") or 0),
        "attention.rope_layout": "2d-half-split-height-width", "image.patch_layout": "channel-major",
        "image.layout": "n", "image.layout_recipe": "row-major",
        "image.sentinel_types": "start,image,newline,end", "aligner.padding": "bottom-right",
        "aligner.patch_layout": "channel-first-unfold", "aligner.activation": "gelu-exact",
        "image.normalization_mean": [.5, .5, .5], "image.normalization_std": [.5, .5, .5],
        "checkpoint": checkpoint_name}.items()})
    if not math.isfinite(values[PREFIX+"rope.freq_base"]) or values[PREFIX+"rope.freq_base"] <= 0:
        raise ValueError("invalid vision RoPE base")
    if not math.isfinite(values[PREFIX+"image.max_aspect_ratio"]) or values[PREFIX+"image.max_aspect_ratio"] < 0:
        raise ValueError("invalid vision aspect ratio")
    return {"general.architecture": "deepseek4_vision", "general.type": "mmproj",
            "general.alignment": 32, **values}


def plan_export(checkpoint: Path) -> dict:
    checkpoint = checkpoint.resolve()
    config_bytes = (checkpoint / "config.json").read_bytes()
    config = json.loads(config_bytes)
    expected = tensor_shapes(config)
    values = metadata(config, checkpoint.name)
    index_bytes = (checkpoint / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    selected = {n for n in index if n.startswith(("vision.", "aligner.", "image_"))}
    if selected != set(expected):
        raise ValueError(f"vision tensor set mismatch: missing={sorted(set(expected)-selected)}, "
                         f"extra={sorted(selected-set(expected))}")
    headers, shards, records = {}, {}, []
    for filename in sorted({index[n] for n in selected}):
        path = (checkpoint / filename).resolve()
        if path.parent != checkpoint:
            raise ValueError("vision shard must be directly inside checkpoint")
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ValueError("truncated safetensors header length")
            length = int.from_bytes(length_bytes, "little")
            if not 2 <= length <= 64*1024*1024:
                raise ValueError("invalid safetensors header length")
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError("truncated safetensors header")
            stat = os.fstat(stream.fileno())
            if before != stat:
                raise ValueError("vision source changed while reading header")
        headers[filename] = json.loads(raw)
        shards[filename] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                device=stat.st_dev, inode=stat.st_ino,
                                data_start=8+length, header_sha256=hashlib.sha256(raw).hexdigest())
    for name, shape in expected.items():
        shard = index[name]
        entry = headers[shard].get(name)
        if not entry or entry.get("dtype") != "BF16" or entry.get("shape") != shape:
            raise ValueError(f"vision tensor must preserve official BF16 shape: {name}")
        offsets = entry.get("data_offsets")
        size = math.prod(shape)*2
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                any(type(n) is not int for n in offsets) or offsets[0] < 0 or
                offsets[1]-offsets[0] != size or
                shards[shard]["data_start"]+offsets[1] > shards[shard]["bytes"]):
            raise ValueError(f"invalid vision tensor range: {name}")
        records.append(dict(name=name, shape=shape, dtype="BF16", shard=shard,
                            offset=shards[shard]["data_start"]+offsets[0], bytes=size))
    for shard in shards:
        ranges = sorted((t["offset"], t["offset"]+t["bytes"]) for t in records if t["shard"] == shard)
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError("overlapping vision tensor ranges")
    source = dict(config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                  index_sha256=hashlib.sha256(index_bytes).hexdigest(), shards=shards)
    identity = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    return dict(source_identity=identity, recipe=RECIPE, source=source, metadata=values,
                tensors=records, payload_bytes=sum(t["bytes"] for t in records))


def _string(value: str) -> bytes:
    raw = value.encode("utf8")
    return struct.pack("<Q", len(raw))+raw


def _value(value) -> bytes:
    if type(value) is int:
        return struct.pack("<II", 4, value)  # GGUF UINT32
    if type(value) is float:
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8)+_string(value)
    if isinstance(value, list) and all(type(n) is float for n in value):
        return struct.pack("<IIQ", 9, 6, len(value))+struct.pack("<"+"f"*len(value), *value)
    raise ValueError("unsupported vision GGUF metadata type")


def write_vision_gguf(checkpoint: Path, output: Path, plan: dict) -> dict:
    """Write a private file; caller holds preparation lock and publishes atomically."""
    values = dict(plan["metadata"], **{"deepseek4.vision.source_identity": plan["source_identity"]})
    records, offset, table = plan["tensors"], 0, bytearray()
    for record in records:
        table += _string(record["name"])+struct.pack("<I", len(record["shape"]))
        table += struct.pack("<"+"Q"*len(record["shape"]), *reversed(record["shape"]))
        table += struct.pack("<IQ", 30, offset)  # GGML BF16, unchanged source bytes
        offset = (offset+record["bytes"]+31)//32*32
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with output.open("wb") as stream:
        stream.write(struct.pack("<4sIQQ", b"GGUF", 3, len(records), len(values)))
        for name, value in values.items():
            stream.write(_string(name)+_value(value))
        stream.write(table)
        stream.write(b"\0"*((-stream.tell()) % 32))
        for record in records:
            digest = hashlib.sha256()
            with (checkpoint / record["shard"]).open("rb") as source:
                source.seek(record["offset"])
                remaining = record["bytes"]
                while remaining:
                    chunk = source.read(min(remaining, 1024*1024))
                    if not chunk:
                        raise ValueError("source truncated during vision export")
                    stream.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
            hashes[record["name"]] = digest.hexdigest()
            stream.write(b"\0"*((-record["bytes"]) % 32))
        stream.flush()
        os.fsync(stream.fileno())
    if plan_export(checkpoint) != plan:
        raise ValueError("vision source changed during export")
    return dict(tensor_sha256=hashes, tensor_count=len(records), payload_bytes=plan["payload_bytes"])
