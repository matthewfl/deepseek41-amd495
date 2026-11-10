"""Server-owned, locked and restartable official-checkpoint preparation."""
from __future__ import annotations

from contextlib import closing

import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

from build_catalog import build_catalog
from repair_compression_metadata import repair_main_metadata
from checkpoint_metadata import build_draft_metadata, build_metadata

RECIPE = "ds41-iq2-iq2-q2k-native-row264-v1"
COMPONENTS = ["w1.weight", "w3.weight", "w2.weight", "w1.scale", "w3.scale", "w2.scale"]


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def official_index(catalog: Path, checkpoint: Path) -> dict:
    """Translate the validated range catalog into the native registry interface."""
    with closing(sqlite3.connect(catalog)) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        config = json.loads((checkpoint / "config.json").read_text())["text_config"]
        shards = {}
        for name, size, mtime, start, digest in db.execute(
                "SELECT name,bytes,mtime_ns,data_start,header_sha256 FROM shards"):
            path = checkpoint / name
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                raise ValueError(f"source shard changed while preparing: {name}")
            shards[name] = dict(path=str(path), file_bytes=size, file_mtime_ns=mtime,
                                file_device=stat.st_dev, file_inode=stat.st_ino,
                                data_start=start, header_sha256=digest)
        grouped = {}
        query = """SELECT e.layer,e.expert,e.projection,e.kind,t.name,t.shard,t.offset,t.bytes,t.dtype,t.shape
                   FROM expert_parts e JOIN tensors t ON t.name=e.tensor WHERE e.family='main'
                   ORDER BY e.layer,e.expert"""
        for layer, expert, projection, kind, name, shard, offset, size, dtype, shape in db.execute(query):
            slot = COMPONENTS.index(projection + "." + kind)
            part = dict(shards[shard], slot=slot, tensor=name, offset=offset,
                        bytes=size, dtype=dtype, shape=json.loads(shape))
            grouped.setdefault((layer, expert), {})[slot] = part
    experts = []
    for (layer, expert), parts in sorted(grouped.items()):
        if sorted(parts) != list(range(6)):
            raise ValueError("incomplete expert source index")
        ordered = [parts[i] for i in range(6)]
        experts.append(dict(layer=layer, expert=expert, family="main", format=4,
                            parts=ordered, total_bytes=sum(p["bytes"] for p in ordered)))
    return dict(schema="ds41-official-fp4-ranges-v1", format=4, payload_read=False,
                payload_hashes_verified=False, component_order=COMPONENTS,
                source_root=str(checkpoint), source_identity=metadata["source_identity"],
                source_revision=metadata["source_revision"], config_sha256=metadata["config_sha256"],
                index_sha256=metadata["index_sha256"], dim=config["hidden_size"],
                inter=config["moe_intermediate_size"], experts=experts)


def artifact_record(path: Path) -> dict:
    """Bounded integrity check plus identity of the immutable completed artifact.

    Payloads are verified by the converter before publication. Reuse checks the
    header and the recorded file identity, rather than rereading hundreds of GB.
    """
    with path.open("rb") as stream:
        prefix = stream.read(24)
        if len(prefix) != 24 or prefix[:4] != b"GGUF":
            raise ValueError("prepared artifact is not a GGUF")
        # The bounded prefix hash detects header edits; stat identity detects
        # replacement/truncation and ordinary in-place changes elsewhere.
        stream.seek(0)
        header = stream.read(4 * 1024 * 1024)
        stat = os.fstat(stream.fileno())
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, device=stat.st_dev,
                inode=stat.st_ino, prefix_sha256=hashlib.sha256(header).hexdigest())


def source_fingerprint(checkpoint: Path, catalog: Path) -> dict:
    """Bind cache reuse to source payload versions without rereading all weights.

    Hub commit/ETag records are retained when present. Stat identity detects
    ordinary local payload changes even when headers/configuration are identical.
    These are immutable-source guards, not a claim of fresh full payload hashing.
    """
    shards = []
    with closing(sqlite3.connect(catalog)) as db:
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        for name, size, mtime, digest in db.execute(
                "SELECT name,bytes,mtime_ns,header_sha256 FROM shards ORDER BY name"):
            stat = (checkpoint / name).stat()
            if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                raise ValueError(f"source changed since catalog creation: {name}")
            shard = dict(name=name, bytes=size, mtime_ns=mtime, device=stat.st_dev,
                         inode=stat.st_ino, header_sha256=digest)
            hub = checkpoint / ".cache/huggingface/download" / (name + ".metadata")
            if hub.is_file():
                lines = hub.read_text().splitlines()
                if len(lines) < 2 or len(lines[0]) != 40 or len(lines[1]) != 64 or any(
                        char not in "0123456789abcdef" for char in lines[0] + lines[1]):
                    raise ValueError(f"invalid Hugging Face source metadata: {name}")
                shard.update(hub_commit=lines[0], expected_payload_sha256=lines[1])
            shards.append(shard)
    commits = {entry["hub_commit"] for entry in shards if "hub_commit" in entry}
    if len(commits) > 1:
        raise ValueError("checkpoint shards have inconsistent Hugging Face revisions")
    payload = dict(schema=1, config_sha256=metadata["config_sha256"],
                   index_sha256=metadata["index_sha256"],
                   tokenizer_sha256=hashlib.sha256((checkpoint / "tokenizer.json").read_bytes()).hexdigest()
                   if (checkpoint / "tokenizer.json").is_file() else None,
                   shards=shards, payload_rehashed=False)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(payload, fingerprint=digest)


def _target(state: Path, identity: str, recipe: str, source: dict) -> Path:
    target = state / "prepared" / identity / recipe
    provenance = target / "source.json"
    if provenance.is_file() and json.loads(provenance.read_text()) != source:
        # Different payloads can have identical tensor headers. Keep their
        # derived artifacts separately instead of reusing or overwriting them.
        target = target.with_name(recipe + "-" + source["fingerprint"])
        provenance = target / "source.json"
    if provenance.is_file():
        if json.loads(provenance.read_text()) != source:
            raise ValueError(f"prepared source fingerprint does not match: {target}")
    else:
        if (target / "model.gguf").exists() or (target / "model.gguf.partial").exists():
            raise ValueError(f"prepared artifact has no source fingerprint: {target}")
        atomic_json(provenance, source)
    return target


def _catalog(checkpoint: Path, state: Path) -> tuple[Path, str, str]:
    catalog = state / "checkpoint.sqlite"
    revision = hashlib.sha256((checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest()
    summary = build_catalog(checkpoint, catalog, revision, replace=True)
    return catalog, revision, summary["source_identity"]


def _prepare_artifact(checkpoint: Path, state: Path, converter: Path, threads: int,
                      identity: str, revision: str, recipe: str, selector: str,
                      metadata_builder, source: dict) -> Path:
    target = _target(state, identity, recipe, source)
    target.mkdir(parents=True, exist_ok=True)
    model, manifest = target / "model.gguf", target / "manifest.json"
    if recipe == RECIPE:
        repair_main_metadata(checkpoint, target, identity, recipe, source["fingerprint"],
                             atomic_json, artifact_record)
    if manifest.exists() and model.exists():
        recorded = json.loads(manifest.read_text())
        if (recorded.get("recipe") == recipe and recorded.get("source_identity") == identity
                and recorded.get("artifact") == artifact_record(model)
                and recorded.get("source_fingerprint", source["fingerprint"]) == source["fingerprint"]):
            if "source_fingerprint" not in recorded:
                atomic_json(manifest, dict(recorded, source_fingerprint=source["fingerprint"]))
            print(f"[prepare] reusing validated {recipe} artifacts", flush=True)
            return model
        raise ValueError(f"cached artifact changed; refusing silent reuse: {model}")
    if not model.exists():
        metadata_path = target / "metadata.json"
        print(f"[prepare] constructing {recipe} metadata", flush=True)
        atomic_json(metadata_path, metadata_builder(checkpoint, identity))
        if not converter.is_file() or not os.access(converter, os.X_OK):
            raise ValueError(f"build the checkpoint converter first: {converter}")
        print(f"[prepare] creating {recipe}; progress is reported per expert", flush=True)
        subprocess.run([str(converter), "--input", str(checkpoint), "--output", str(model),
                        "--metadata", str(metadata_path), selector, "--absmax-only",
                        "--threads", str(min(32, max(1, threads)))], check=True)
        after = build_catalog(checkpoint, state / "checkpoint.sqlite", revision, replace=True)
        if after["source_identity"] != identity or source_fingerprint(checkpoint, state / "checkpoint.sqlite") != source:
            raise ValueError("official checkpoint changed during conversion")
    # The receipt is durable before model.gguf's atomic rename. It proves a
    # converter completed validation even if startup died before its manifest.
    receipt_path = Path(str(model) + ".completed.json")
    if not receipt_path.is_file():
        raise ValueError(f"prepared artifact has no completion receipt: {model}")
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("schema") != 1 or receipt.get("source_identity") != identity
            or receipt.get("artifact") != artifact_record(model)):
        raise ValueError(f"prepared artifact completion receipt does not match: {model}")
    atomic_json(manifest, dict(receipt, recipe=recipe, source_fingerprint=source["fingerprint"]))
    return model


def prepare(checkpoint: Path, state: Path, converter: Path, threads: int = 8) -> tuple[Path, Path]:
    checkpoint, state = checkpoint.resolve(), state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with (state / "preparation.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog, revision, identity = _catalog(checkpoint, state)
        source = source_fingerprint(checkpoint, catalog)
        target = _target(state, identity, RECIPE, source)
        index = target / "official-experts.json"
        # Refresh descriptor identity: moving immutable sources can change inode.
        atomic_json(index, official_index(catalog, checkpoint))
        model = _prepare_artifact(checkpoint, state, converter, threads, identity, revision,
                                  RECIPE, "--adaptive-baseline", build_metadata, source)
        return model, index


def prepare_draft(checkpoint: Path, state: Path, converter: Path, threads: int = 8) -> Path:
    """Prepare the official MTP predictor independently of the main artifact."""
    checkpoint, state = checkpoint.resolve(), state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with (state / "preparation.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog, revision, identity = _catalog(checkpoint, state)
        source = source_fingerprint(checkpoint, catalog)
        return _prepare_artifact(checkpoint, state, converter, threads, identity, revision,
                                 "ds41-mtp-native-v1", "--draft", build_draft_metadata, source)


def prepare_vision(checkpoint: Path, state: Path) -> Path:
    """Prepare the optional vision component independently of language weights.

    All official BF16 bytes are retained. A completed receipt permits recovery
    after publication or before the final rename without re-exporting payloads.
    """
    from vision_checkpoint import plan_export, write_vision_gguf, RECIPE as vision_recipe

    checkpoint, state = checkpoint.resolve(), state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with (state / "preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = plan_export(checkpoint)
        target = state / "prepared" / plan["source_identity"] / vision_recipe
        target.mkdir(parents=True, exist_ok=True)
        output, partial = target / "vision.gguf", target / "vision.gguf.partial"
        receipt_path, manifest_path = target / "vision.gguf.completed.json", target / "manifest.json"
        atomic_json(target / "source.json", plan)
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
        if receipt is not None:
            if receipt.get("recipe") != vision_recipe or receipt.get("source_identity") != plan["source_identity"]:
                raise ValueError("vision completion receipt does not match source")
            candidate = output if output.exists() else partial
            if not candidate.exists() or artifact_record(candidate) != receipt["artifact"]:
                raise ValueError("completed vision artifact changed")
        else:
            if output.exists():
                raise ValueError("vision artifact has no completion receipt")
            result = write_vision_gguf(checkpoint, partial, plan)
            receipt = dict(recipe=vision_recipe, source_identity=plan["source_identity"],
                           artifact=artifact_record(partial), **result)
            atomic_json(receipt_path, receipt)
        if not output.exists():
            os.replace(partial, output)
            directory = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        atomic_json(manifest_path, dict(schema="ds41-vision-preparation-v1", path=str(output),
                                       dtype="BF16", lossless=True, **receipt))
        return output
