"""CPU control-flow test: mocked payload reader, real file guards/epochs/proof IO.

This is not native payload, model quality, residency or inference qualification.
"""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch
import torch
from ds41_model import TargetRuntime
from ds41_external_base import ExternalCompactStore, RELEASE_CODEC
from ds41_artifacts import ArtifactKey
from ds41_expert_versions import ExpertVersion, PrecisionManifest

torch.set_num_threads(1)


class Verifier:
    opened = closed = cache_closed = reads = 0
    sha = "b" * 64

    def __init__(self, catalog):
        Verifier.opened += 1
        self.store = SimpleNamespace(
            cache=lambda budget, workers: SimpleNamespace(
                request=self.request, close=self.close_cache
            )
        )

    def request(self, key):
        Verifier.reads += 1
        part = SimpleNamespace(
            metadata=dict(
                sha256_scope="expert", source_identity="a" * 64, sha256=Verifier.sha
            )
        )
        source = SimpleNamespace(part=lambda *args: part, close=lambda: None)
        return SimpleNamespace(result=lambda: source, close=lambda: None)

    def close_cache(self):
        Verifier.cache_closed += 1

    def close(self):
        Verifier.closed += 1


with tempfile.TemporaryDirectory(dir="cache") as directory:
    root = Path(directory).resolve()
    weight = root / "part.safetensors"
    header = b"{}"
    weight.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")
    initial = weight.stat()
    catalog = root / "catalog.sqlite"
    with sqlite3.connect(catalog) as db:
        db.execute("create table metadata(key text,value text)")
        db.executemany(
            "insert into metadata values(?,?)",
            [("source_root", str(root)), ("source_identity", "a" * 64)],
        )
        db.execute(
            "create table shards(name text,bytes integer,mtime_ns integer,data_start integer,header_sha256 text)"
        )
        db.execute(
            "insert into shards values(?,?,?,?,?)",
            (
                weight.name,
                initial.st_size,
                initial.st_mtime_ns,
                10,
                hashlib.sha256(header).hexdigest(),
            ),
        )
    key = ("main", 0, 0)
    version = ExpertVersion(
        key, ArtifactKey("a" * 64, "b" * 64, *key, RELEASE_CODEC), "c" * 64
    )
    store = ExternalCompactStore.__new__(ExternalCompactStore)
    store.root = root / "store"
    store.root.mkdir()
    store.header = SimpleNamespace(path=root / "release.gguf")
    store.load_manifest = lambda: (version,)
    runtime = TargetRuntime.__new__(TargetRuntime)
    runtime._call_lock = threading.RLock()
    runtime._check_context = lambda: None
    runtime.compiled_math_enabled = False
    runtime.position = 0
    runtime._failed = False
    runtime._contexts = SimpleNamespace(saved={}, contexts={})
    runtime.checkpoint = SimpleNamespace(
        catalog=catalog, metadata={"source_identity": "a" * 64}
    )
    runtime.pool = SimpleNamespace(sidecars=store, _source_hashes={key: "0" * 64})

    def assign(**kwargs):
        runtime.precision_manifest = PrecisionManifest()
        return runtime.assign_experimental_external_base(**kwargs)

    with patch("ds41_model.NativeCheckpoint", Verifier):
        first = assign()
        assert not first["source_verification_reused"] and Verifier.reads == 1
        assert (
            runtime.precision_manifest.epoch == 1
            and runtime.pool._source_hashes[key] == "b" * 64
        )
        second = assign()
        assert second["source_verification_reused"] and Verifier.reads == 1
        forced = assign(reuse_source_verification=False)
        assert not forced["source_verification_reused"] and Verifier.reads == 2
        (store.root / "native-verification.json").write_text("corrupt")
        fallback = assign()
        assert not fallback["source_verification_reused"] and Verifier.reads == 3
        with weight.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\xff")
        os.utime(weight, ns=(initial.st_atime_ns, initial.st_mtime_ns))
        Verifier.sha = "d" * 64
        try:
            assign()
        except ValueError as error:
            assert "canonical source hash mismatch" in str(error)
        else:
            raise AssertionError("source change accepted")
        assert runtime.precision_manifest.epoch == 0
        assert (
            Verifier.reads == 4
            and Verifier.opened == Verifier.closed == Verifier.cache_closed == 4
        )
    result = dict(
        status="PASS",
        first_verifies=True,
        unchanged_reuses=True,
        force_reverification_reads_again=True,
        corrupt_proof_falls_back=True,
        changed_payload_and_hash_cannot_publish=True,
        fresh_reader_used_instead_of_pool_hash_cache=True,
        readers_and_caches_closed_on_failure=True,
        mocked_native_payload_reader=True,
        scope=__doc__,
    )
    Path("records/source-proof-assignment.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))
