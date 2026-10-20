"""Metadata-only official FP4 source export for asynchronous hot expert loading.

The catalog and its existing safetensors header validator remain authoritative.
Export never reads expert payloads. Workers must validate opened descriptor
identity before/after a bounded read, then hash loaded bytes before publication.
"""

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
from urllib.parse import quote

_builder_spec = importlib.util.spec_from_file_location(
    "ds41_existing_catalog_builder",
    Path(__file__).resolve().parents[1] / "tools/build_catalog.py",
)
_builder = importlib.util.module_from_spec(_builder_spec)
_builder_spec.loader.exec_module(_builder)
ORDER = (
    ("w1", "weight"),
    ("w3", "weight"),
    ("w2", "weight"),
    ("w1", "scale"),
    ("w3", "scale"),
    ("w2", "scale"),
)
SCHEMA = "ds41-official-fp4-ranges-v1"
HEADER_CAP = 64 << 20


def fingerprint(st):
    return dict(
        file_bytes=st.st_size,
        file_mtime_ns=st.st_mtime_ns,
        file_device=st.st_dev,
        file_inode=st.st_ino,
    )


def bounded_digest(path):
    with path.open("rb") as f:
        before = os.fstat(f.fileno())
        if not 0 <= before.st_size <= HEADER_CAP:
            raise ValueError("source metadata exceeds bounded size")
        data = f.read(HEADER_CAP + 1)
        if len(data) != before.st_size or fingerprint(
            os.fstat(f.fileno())
        ) != fingerprint(before):
            raise ValueError("source metadata changed")
        return hashlib.sha256(data).hexdigest(), data


def export_ranges(catalog, keys, *, expected_source_identity=None):
    keys = tuple(keys)
    if not keys or len(keys) > 32768 or len(set(keys)) != len(keys):
        raise ValueError("unique bounded expert selection required")
    for family, layer, expert in keys:
        if (
            family not in ("main", "mtp")
            or type(layer) is not int
            or type(expert) is not int
            or min(layer, expert) < 0
        ):
            raise ValueError("invalid expert selection")
    catalog = Path(catalog).resolve(strict=True)
    with sqlite3.connect(
        f'file:{quote(str(catalog),safe="/")}?mode=ro', uri=True
    ) as db:
        db.execute("BEGIN")
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        if (
            metadata.get("schema_version") != "1"
            or metadata.get("native_expert_format") != "e2m1_ue8m0_block32"
        ):
            raise ValueError("unsupported native catalog")
        root = Path(metadata["source_root"]).resolve(strict=True)
        config_hash, config_raw = bounded_digest(root / "config.json")
        index_hash, _ = bounded_digest(root / "model.safetensors.index.json")
        if (
            config_hash != metadata["config_sha256"]
            or index_hash != metadata["index_sha256"]
        ):
            raise ValueError("checkpoint config/index identity mismatch")
        shards = list(
            db.execute(
                "SELECT name,bytes,header_sha256,prior_verified_sha256 FROM shards ORDER BY name"
            )
        )
        identity_data = dict(
            revision=metadata["source_revision"],
            config_sha256=config_hash,
            index_sha256=index_hash,
            shard_headers=shards,
        )
        identity = hashlib.sha256(
            json.dumps(identity_data, sort_keys=True).encode()
        ).hexdigest()
        if identity != metadata["source_identity"] or (
            expected_source_identity is not None
            and identity != expected_source_identity
        ):
            raise ValueError("checkpoint source identity mismatch")
        config = _builder.decode_json(config_raw)["text_config"]
        dim, inter = config["hidden_size"], config["moe_intermediate_size"]
        validated = {}
        result = []
        for family, layer, expert in keys:
            prefix = "layers" if family == "main" else "mtp"
            n_layers = (
                config["num_hidden_layers"]
                if family == "main"
                else config.get("num_nextn_predict_layers", 0)
            )
            n_experts = (
                config["n_routed_experts"]
                if family == "main"
                else config.get("dspark_n_routed_experts", 0)
            )
            if layer >= n_layers or expert >= n_experts:
                raise ValueError("expert outside configured universe")
            rows = db.execute(
                """SELECT p.projection,p.kind,t.name,t.dtype,t.shape,t.offset,t.bytes,
                               s.name,s.bytes,s.mtime_ns,s.data_start,s.header_sha256
                               FROM expert_parts p JOIN tensors t ON p.tensor=t.name
                               JOIN shards s ON s.name=t.shard WHERE p.family=? AND p.layer=? AND p.expert=?""",
                (family, layer, expert),
            ).fetchall()
            parts = {(r[0], r[1]): r for r in rows}
            if len(rows) != 6 or set(parts) != set(ORDER):
                raise ValueError("incomplete or duplicate expert catalog")
            exported = []
            for slot, (projection, kind) in enumerate(ORDER):
                row = parts[projection, kind]
                (
                    _,
                    _,
                    name,
                    dtype,
                    shape_raw,
                    offset,
                    size,
                    shard,
                    file_bytes,
                    mtime,
                    data_start,
                    header_hash,
                ) = row
                shape = json.loads(shape_raw)
                n, k = (dim, inter) if projection == "w2" else (inter, dim)
                expected_dtype = "I8" if kind == "weight" else "F8_E8M0"
                expected_shape = [n, k // 2] if kind == "weight" else [n, k // 32]
                if (
                    name != f"{prefix}.{layer}.ffn.experts.{expert}.{projection}.{kind}"
                    or dtype != expected_dtype
                    or shape != expected_shape
                    or size != math.prod(expected_shape)
                ):
                    raise ValueError("invalid canonical expert geometry")
                if (
                    not 0 <= data_start <= offset <= file_bytes
                    or not 0 < size <= file_bytes - offset
                ):
                    raise ValueError("source range outside shard")
                if shard not in validated:
                    path = _builder.contained(root, shard)
                    header, st, start, digest = _builder.read_header(path)
                    if (
                        st.st_size != file_bytes
                        or st.st_mtime_ns != mtime
                        or start != data_start
                        or digest != header_hash
                    ):
                        raise ValueError("catalog source shard changed")
                    validated[shard] = (path, header, fingerprint(st))
                path, header, stat = validated[shard]
                entry = header.get(name)
                if entry != {
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset - data_start, offset - data_start + size],
                }:
                    raise ValueError(
                        "catalog range differs from actual safetensors header"
                    )
                exported.append(
                    dict(
                        slot=slot,
                        tensor=name,
                        path=str(path),
                        offset=offset,
                        bytes=size,
                        dtype=dtype,
                        shape=shape,
                        data_start=data_start,
                        header_sha256=header_hash,
                        **stat,
                    )
                )
            result.append(
                dict(
                    family=family,
                    layer=layer,
                    expert=expert,
                    format=4,
                    total_bytes=sum(p["bytes"] for p in exported),
                    parts=exported,
                )
            )
    return dict(
        schema=SCHEMA,
        source_identity=identity,
        source_revision=metadata["source_revision"],
        source_root=str(root),
        dim=dim,
        inter=inter,
        format=4,
        component_order=[f"{p}.{k}" for p, k in ORDER],
        config_sha256=config_hash,
        index_sha256=index_hash,
        payload_read=False,
        payload_hashes_verified=False,
        experts=result,
    )


class ValidatedRange:
    """Opened descriptor pins file identity; hash validates header, not payload.

    A replacement path cannot redirect this descriptor. In-place mutation is
    detected by stat checks. Payload SHA256 is computed only when worker reads.
    """

    def __init__(self, part):
        self.part = dict(part)
        self.fd = None
        if (
            type(part["offset"]) is not int
            or type(part["bytes"]) is not int
            or not 0 < part["bytes"] <= 32 << 20
        ):
            raise ValueError("bounded positive native expert part required")
        if (
            not part["data_start"] <= part["offset"] <= part["file_bytes"]
            or part["bytes"] > part["file_bytes"] - part["offset"]
        ):
            raise ValueError("invalid source range")
        fd = os.open(part["path"], os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            self.fd = fd
            self.check()
            prefix = os.pread(fd, 8, 0)
            if len(prefix) != 8:
                raise ValueError("truncated safetensors prefix")
            (length,) = struct.unpack("<Q", prefix)
            if not 2 <= length <= HEADER_CAP or length + 8 != part["data_start"]:
                raise ValueError("source header length changed")
            raw = os.pread(fd, length, 8)
            if (
                len(raw) != length
                or hashlib.sha256(raw).hexdigest() != part["header_sha256"]
            ):
                raise ValueError("source header hash mismatch")
            header = _builder.decode_json(raw)
            expected = dict(
                dtype=part["dtype"],
                shape=part["shape"],
                data_offsets=[
                    part["offset"] - part["data_start"],
                    part["offset"] - part["data_start"] + part["bytes"],
                ],
            )
            if header.get(part["tensor"]) != expected:
                raise ValueError("range/header mismatch")
            self.check()
        except BaseException:
            os.close(fd)
            self.fd = None
            raise

    def check(self):
        if self.fd is None:
            raise RuntimeError("source descriptor closed")
        if fingerprint(os.fstat(self.fd)) != {
            key: self.part[key]
            for key in ("file_bytes", "file_mtime_ns", "file_device", "file_inode")
        }:
            raise ValueError("source descriptor identity changed")

    def read(self):
        self.check()
        data = os.pread(self.fd, self.part["bytes"], self.part["offset"])
        if len(data) != self.part["bytes"]:
            raise ValueError("truncated expert part")
        self.check()
        return data, hashlib.sha256(data).hexdigest()

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
