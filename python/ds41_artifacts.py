"""Checksummed immutable expert sidecars and atomic version references.

Raw bytes only: no pickle, executable metadata or native-checkpoint mutation.
A record is durable before its logical reference can point at it. Old immutable
records survive replacement for rollback; quota/garbage collection is separate.
"""

from dataclasses import asdict, dataclass
import hashlib
import errno
import fcntl
import json
import os
from pathlib import Path
import struct
import tempfile

MAGIC = b"DS41Q01\0"
MAX_HEADER = 16384


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def valid_hash(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


@dataclass(frozen=True)
class ArtifactKey:
    source_identity: str
    source_sha256: str
    family: str
    layer: int
    expert: int
    codec: str
    calibration_sha256: str = "none"

    def validate(self):
        if not valid_hash(self.source_identity) or not valid_hash(self.source_sha256):
            raise ValueError("invalid source identity/hash")
        if (
            self.family not in ("main", "mtp")
            or type(self.layer) is not int
            or type(self.expert) is not int
            or min(self.layer, self.expert) < 0
        ):
            raise ValueError("invalid expert identity")
        if not isinstance(self.codec, str) or not 1 <= len(self.codec) <= 128:
            raise ValueError("invalid codec identity")
        if self.calibration_sha256 != "none" and not valid_hash(
            self.calibration_sha256
        ):
            raise ValueError("invalid calibration identity")

    @property
    def id(self):
        self.validate()
        return digest(canonical(asdict(self)))


@dataclass(frozen=True)
class Artifact:
    key: ArtifactKey
    record_id: str
    shapes: dict
    payloads: dict


class SidecarStore:
    def __init__(self, root, *, max_record_bytes=64 << 20, max_store_bytes=8 << 30):
        if type(max_record_bytes) is not int or not 0 < max_record_bytes <= 256 << 20:
            raise ValueError("invalid sidecar size limit")
        if type(max_store_bytes) is not int or max_store_bytes < 1:
            raise ValueError("invalid sidecar disk quota")
        self.max_store_bytes = max_store_bytes
        self.root = Path(root)
        self.records, self.refs = self.root / "records", self.root / "refs"
        self.records.mkdir(parents=True, exist_ok=True)
        self.refs.mkdir(exist_ok=True)
        self.max_record_bytes = max_record_bytes

    @staticmethod
    def shapes_valid(shapes):
        if not isinstance(shapes, dict) or set(shapes) != {"w1", "w2", "w3"}:
            raise ValueError("three expert matrices required")
        for shape in shapes.values():
            if (
                not isinstance(shape, (list, tuple))
                or len(shape) != 2
                or any(type(v) is not int for v in shape)
            ):
                raise ValueError("invalid matrix shape")
            n, k = shape
            if not 0 < n <= 1 << 20 or not 0 < k <= 8192 or k % 32:
                raise ValueError("matrix exceeds codec bounds")
        if tuple(shapes["w1"]) != tuple(shapes["w3"]) or tuple(shapes["w2"]) != tuple(
            reversed(shapes["w1"])
        ):
            raise ValueError("inconsistent expert matrix shapes")

    @staticmethod
    def sync_dir(path):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _atomic(self, path, data, *, immutable=False):
        fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if immutable:
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    with path.open("rb") as existing:
                        if existing.read(len(data) + 1) != data:
                            raise ValueError("immutable sidecar collision/corruption")
                temporary.unlink()
            else:
                os.replace(temporary, path)
            self.sync_dir(path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def put(self, key, shapes, payloads):
        key.validate()
        self.shapes_valid(shapes)
        if not isinstance(payloads, dict) or set(payloads) != set(shapes):
            raise ValueError("missing matrix payload")
        parts = {}
        total = 0
        for name in ("w1", "w2", "w3"):
            n, k = shapes[name]
            payload = payloads[name]
            size = n * (k // 32) * 10
            if not isinstance(payload, bytes) or len(payload) != size:
                raise ValueError("invalid packed FP2S payload size")
            # Reject reserved scale codes before making a record visible.
            if any(
                (payload[i] & 127) == 127
                for off in (8, 9)
                for i in range(off, size, 10)
            ):
                raise ValueError("invalid packed FP2S scale")
            parts[name] = dict(
                shape=list(shapes[name]), bytes=size, sha256=digest(payload)
            )
            total += size
        if total > self.max_record_bytes:
            raise MemoryError("sidecar payload exceeds record budget")
        header = canonical(
            dict(version=1, format="rocmfp2s-block32-10b", key=asdict(key), parts=parts)
        )
        if len(header) > MAX_HEADER:
            raise ValueError("oversized sidecar header")
        record = (
            MAGIC
            + struct.pack("<I", len(header))
            + header
            + b"".join(payloads[n] for n in ("w1", "w2", "w3"))
        )
        record_id = digest(record)
        # Serialize writers across service instances. Orphans and retained
        # rollback records count against the quota too; none is silently deleted.
        with (self.root / "writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            target = self.records / (record_id + ".dse")
            if not target.exists():
                used = sum(p.stat().st_size for p in self.records.iterdir())
                if used + len(record) > self.max_store_bytes:
                    raise OSError(errno.ENOSPC, "sidecar disk quota reached")
            self._atomic(target, record, immutable=True)
            self._atomic(self.refs / key.id, (record_id + "\n").encode())
        return record_id

    def get(self, key):
        key.validate()
        try:
            with (self.refs / key.id).open("rb") as stream:
                ref = stream.read(66)
        except FileNotFoundError:
            return None
        if len(ref) != 65 or ref[-1:] != b"\n":
            raise ValueError("invalid sidecar reference")
        try:
            record_id = ref[:-1].decode()
        except UnicodeError as exc:
            raise ValueError("invalid sidecar reference") from exc
        if not valid_hash(record_id):
            raise ValueError("invalid sidecar reference")
        return self.read_record(key, record_id)

    def read_record(self, key, record_id):
        key.validate()
        if not valid_hash(record_id):
            raise ValueError("invalid record identity")
        with (self.records / (record_id + ".dse")).open("rb") as stream:
            record = stream.read(self.max_record_bytes + MAX_HEADER + 13)
            if stream.read(1):
                raise MemoryError("sidecar exceeds read budget")
        if digest(record) != record_id or record[:8] != MAGIC or len(record) < 12:
            raise ValueError("corrupt sidecar record")
        size = struct.unpack("<I", record[8:12])[0]
        if not 0 < size <= MAX_HEADER or size + 12 > len(record):
            raise ValueError("invalid sidecar header size")
        try:
            header = json.loads(record[12 : 12 + size])
            if (
                set(header) != {"version", "format", "key", "parts"}
                or header["version"] != 1
                or header["format"] != "rocmfp2s-block32-10b"
                or header["key"] != asdict(key)
            ):
                raise ValueError("sidecar provenance mismatch")
            parts = header["parts"]
            shapes = {n: part["shape"] for n, part in parts.items()}
            self.shapes_valid(shapes)
            offset = 12 + size
            payloads = {}
            for name in ("w1", "w2", "w3"):
                n, k = shapes[name]
                length = n * (k // 32) * 10
                part = parts[name]
                if set(part) != {"shape", "bytes", "sha256"} or part["bytes"] != length:
                    raise ValueError("sidecar matrix metadata mismatch")
                data = record[offset : offset + length]
                if len(data) != length or digest(data) != part["sha256"]:
                    raise ValueError("sidecar matrix checksum mismatch")
                if any(
                    (data[i] & 127) == 127
                    for off in (8, 9)
                    for i in range(off, length, 10)
                ):
                    raise ValueError("invalid packed FP2S scale")
                payloads[name] = data
                offset += length
            if offset != len(record) or offset - 12 - size > self.max_record_bytes:
                raise ValueError("sidecar payload length mismatch")
        except (
            KeyError,
            TypeError,
            AttributeError,
            UnicodeError,
            json.JSONDecodeError,
        ) as exc:
            raise ValueError("invalid sidecar structure") from exc
        return Artifact(key, record_id, shapes, payloads)
