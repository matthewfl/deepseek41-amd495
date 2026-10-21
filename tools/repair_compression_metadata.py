"""Bounded, journaled repair of the original main/MTP compression metadata bug.

Only header bytes change. Tensor descriptors and aligned data placement are
preserved verbatim; completed model payloads are never copied or reconverted.
The caller holds the server preparation lock throughout recovery/publication.
"""
import hashlib
import json
import os
from pathlib import Path
import struct

LIMIT = 32 * 1024 * 1024
TAG = "main-compression-ratios-v1"


def corrected_header(model: Path, expected: list[int], count: int) -> tuple[bytes, bytes]:
    with model.open("rb") as stream:
        raw = stream.read(LIMIT)
    if raw[:4] != b"GGUF" or struct.unpack_from("<I", raw, 4)[0] != 3:
        raise ValueError("compression repair requires GGUF v3")
    tensors, keys = struct.unpack_from("<QQ", raw, 8)
    position, alignment, replacement = 24, 32, None
    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def take(size):
        nonlocal position
        if size < 0 or position + size > len(raw):
            raise ValueError("GGUF header exceeds bounded repair window")
        start = position
        position += size
        return raw[start:position]

    def string():
        size = struct.unpack("<Q", take(8))[0]
        return take(size)

    def value(kind):
        if kind == 8:
            string()
        elif kind == 9:
            element, size = struct.unpack("<IQ", take(12))
            if element == 8:
                for _ in range(size):
                    string()
            elif element in widths:
                take(size * widths[element])
            else:
                raise ValueError("unsupported nested GGUF array")
        elif kind in widths:
            take(widths[kind])
        else:
            raise ValueError("unsupported GGUF metadata type")

    for _ in range(keys):
        key = string().decode("utf-8")
        kind = struct.unpack("<I", take(4))[0]
        start = position
        value(kind)
        if key == "general.alignment":
            if kind != 4:
                raise ValueError("unexpected GGUF alignment encoding")
            alignment = struct.unpack_from("<I", raw, start)[0]
        if key == "deepseek41.compress_ratios":
            if kind != 9:
                raise ValueError("unexpected compression metadata encoding")
            element, size = struct.unpack_from("<IQ", raw, start)
            if element not in (4, 10) or size != len(expected):
                raise ValueError("unexpected compression array geometry")
            code = "I" if element == 4 else "Q"
            actual = list(struct.unpack_from("<" + code * size, raw, start + 12))
            if actual != expected:
                raise ValueError("compression metadata differs from official checkpoint")
            replacement = (start, position, struct.pack("<IQ", element, count) +
                           struct.pack("<" + code * count, *expected[:count]))
    for _ in range(tensors):
        string()
        dimensions = struct.unpack("<I", take(4))[0]
        if dimensions > 4:
            raise ValueError("invalid GGUF tensor dimensions")
        take(dimensions * 8 + 4 + 8)  # shape, dtype, unchanged relative offset
    if not replacement or not alignment or alignment & (alignment - 1):
        raise ValueError("missing compression metadata or invalid alignment")
    data_offset = (position + alignment - 1) // alignment * alignment
    if data_offset > len(raw):
        raise ValueError("GGUF header exceeds repair bound")
    start, end, encoded = replacement
    new = raw[:start] + encoded + raw[end:position]
    if (len(new) + alignment - 1) // alignment * alignment != data_offset:
        raise ValueError("compression repair would move tensor payloads")
    return raw[:data_offset], new + bytes(data_offset - len(new))


def repair_main_metadata(checkpoint, target, identity, recipe, fingerprint, atomic_json, artifact_record):
    model = target / "model.gguf"
    metadata_path = target / "metadata.json"
    journal_path = target / "compression-repair.json"
    if not model.exists() or not metadata_path.exists():
        return
    metadata = json.loads(metadata_path.read_text())
    if "deepseek41.compress_ratios" not in metadata and not journal_path.exists():
        return
    config = json.loads((checkpoint / "config.json").read_text())
    text = config["text_config"]
    count = int(text["num_hidden_layers"])
    expected = text["compress_ratios"]
    old_path, new_path = target / "compression-header.old", target / "compression-header.new"
    receipt_path = Path(str(model) + ".completed.json")
    manifest_path = target / "manifest.json"
    if not journal_path.exists():
        if metadata.get("deepseek41.compress_ratios") == expected[:count]:
            return
        if (len(expected) != count + int(text["num_nextn_predict_layers"]) or
                len(expected) <= count or metadata.get("deepseek41.compress_ratios") != expected or
                json.loads(metadata["deepseek41.config"]) != config):
            raise ValueError("unrecognized main compression metadata defect")
        record = artifact_record(model)
        receipt = json.loads(receipt_path.read_text())
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        for item in [receipt] + ([manifest] if manifest else []):
            if (item.get("source_identity") != identity or item.get("artifact") != record or
                    item.get("schema") != 1):
                raise ValueError("compression repair requires validated completion provenance")
        if manifest and (manifest.get("recipe") != recipe or
                         manifest.get("source_fingerprint") != fingerprint):
            raise ValueError("compression repair source/recipe mismatch")
        old, new = corrected_header(model, expected, count)
        for path, data in ((old_path, old), (new_path, new)):
            with path.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        atomic_json(journal_path, dict(schema=1, identity=identity, recipe=recipe,
                    fingerprint=fingerprint, original=record, receipt=receipt,
                    old_sha256=hashlib.sha256(old).hexdigest(),
                    new_sha256=hashlib.sha256(new).hexdigest()))
    journal = json.loads(journal_path.read_text())
    if (journal.get("schema") != 1 or journal.get("identity") != identity or
            journal.get("recipe") != recipe or journal.get("fingerprint") != fingerprint):
        raise ValueError("compression repair journal identity mismatch")
    if any(path.stat().st_size > LIMIT for path in (old_path, new_path)):
        raise ValueError("compression repair backups exceed bounded header window")
    old, new = old_path.read_bytes(), new_path.read_bytes()
    if (len(old) != len(new) or len(old) > LIMIT or
            hashlib.sha256(old).hexdigest() != journal["old_sha256"] or
            hashlib.sha256(new).hexdigest() != journal["new_sha256"]):
        raise ValueError("compression repair journal backup mismatch")
    stat = model.stat()
    original = journal["original"]
    if (stat.st_size, stat.st_dev, stat.st_ino) != (original["bytes"], original["device"], original["inode"]):
        raise ValueError("compression repair model was replaced")
    with model.open("r+b") as stream:
        current = stream.read(len(old))
        if any(c != a and c != b for c, a, b in zip(current, old, new)):
            raise ValueError("compression repair header changed outside journal")
        stream.seek(0)
        stream.write(new)
        stream.flush()
        os.fsync(stream.fileno())
    metadata["deepseek41.compress_ratios"] = expected[:count]
    atomic_json(metadata_path, metadata)
    receipt = dict(journal["receipt"], artifact=artifact_record(model), header_migrations=[TAG])
    atomic_json(receipt_path, receipt)
    atomic_json(manifest_path, dict(receipt, recipe=recipe, source_fingerprint=fingerprint))
    journal_path.unlink()
    directory = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    old_path.unlink(missing_ok=True)
    new_path.unlink(missing_ok=True)
