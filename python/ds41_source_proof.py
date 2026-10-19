"""Source-file guards for reusing a previously verified expert-hash manifest.

This does not derive payload hashes from stat metadata. A proof is written only
AFTER all expert hashes have been verified, with equal source states before and
after. It can reuse those verified hashes while file identity/size/timestamps
and checked safetensors headers are unchanged. Checkpoint files must be immutable
while served; the cache is not authentication against an adversarial local writer.
"""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import struct
from urllib.parse import quote
from ds41_artifacts import canonical, digest


def fingerprint(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def capture_source_state(catalog):
    catalog = Path(catalog).resolve()
    with sqlite3.connect(
        f'file:{quote(str(catalog),safe="/")}?mode=ro', uri=True
    ) as db:
        metadata = dict(db.execute("select key,value from metadata"))
        shards = db.execute(
            "select name,bytes,mtime_ns,data_start,header_sha256 from shards order by name"
        ).fetchall()
    if not 1 <= len(shards) <= 4096:
        raise ValueError("invalid source shard count")
    root = Path(metadata["source_root"]).resolve(strict=True)
    state = dict(
        version=1,
        source_identity=metadata["source_identity"],
        source_root=str(root),
        shards=[],
    )
    for name, size, mtime, start, header_sha in shards:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe source shard path")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("source shard escapes root")
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_size != size
                or before.st_mtime_ns != mtime
            ):
                raise ValueError("source shard stat differs from catalog")
            if not 10 <= start <= 64 * 1024 * 1024 + 8:
                raise ValueError("invalid source header range")
            prefix = stream.read(8)
            if len(prefix) != 8 or struct.unpack("<Q", prefix)[0] != start - 8:
                raise ValueError("source header length changed")
            header = stream.read(start - 8)
            if (
                len(header) != start - 8
                or hashlib.sha256(header).hexdigest() != header_sha
            ):
                raise ValueError("source header hash changed")
            current = fingerprint(os.fstat(stream.fileno()))
        if current != fingerprint(before) or current != fingerprint(path.stat()):
            raise ValueError("source changed during fingerprint capture")
        state["shards"].append(
            dict(
                name=name,
                resolved_path=str(path),
                fingerprint=current,
                header_sha256=header_sha,
            )
        )
    return state


def version_identity(versions):
    # Tie reuse to every actual immutable artifact reference and source digest.
    return digest(
        canonical(
            [
                dict(key=v.key, artifact_id=v.artifact.id, record_id=v.record_id)
                for v in versions
            ]
        )
    )


def proof_bytes(before, after, identity, count):
    if before != after:
        raise ValueError("source changed during expert verification")
    body = dict(
        version=1, source_state=after, manifest_identity=identity, experts=count
    )
    return canonical(dict(sha256=digest(canonical(body)), proof=body))


def proof_matches(path, state, identity, count):
    try:
        with Path(path).open("rb") as stream:
            encoded = stream.read((2 << 20) + 1)
        if len(encoded) > 2 << 20:
            return False
        envelope = json.loads(encoded)
        body = envelope["proof"]
        return envelope["sha256"] == digest(canonical(body)) and body == dict(
            version=1, source_state=state, manifest_identity=identity, experts=count
        )
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return False
