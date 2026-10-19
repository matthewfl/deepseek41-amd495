"""CPU/Torch import manifest validation with a tiny synthetic384-expert file."""

from dataclasses import asdict
import json
from pathlib import Path
import struct
import tempfile
import torch
from ds41_artifacts import canonical, digest
from ds41_external_base import ExternalCompactStore, RELEASE_CODEC

torch.set_num_threads(1)
with tempfile.TemporaryDirectory(dir="cache") as directory:
    root = Path(directory)
    path = root / "tiny.gguf"
    size = 128 * 128 // 32 * 10
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 3, 0))
    for i, surface in enumerate(("gate", "up", "down")):
        name = f"blk.0.ffn_{surface}_exps.weight".encode()
        header.extend(struct.pack("<Q", len(name)) + name)
        header.extend(struct.pack("<IQQQIQ", 3, 128, 128, 384, 107, i * size * 384))
    start = (len(header) + 31) // 32 * 32
    path.write_bytes(header + b"\0" * (start - len(header)) + b"\0" * (size * 384 * 3))
    store = ExternalCompactStore(root / "store", release=path, source_identity="a" * 64)
    try:
        versions = [store.register(("main", 0, e), "b" * 64) for e in range(384)]
        body = dict(
            source_identity="a" * 64,
            release=str(path.resolve()),
            release_fingerprint=list(store.header.fingerprint),
            release_codec=RELEASE_CODEC,
            quality_approved=False,
            records=[
                dict(
                    key=list(v.key), artifact=asdict(v.artifact), record_id=v.record_id
                )
                for v in versions
            ],
        )

        def write(body):
            (store.root / "manifest.json").write_bytes(
                canonical(dict(sha256=digest(canonical(body)), manifest=body))
            )

        write(body)
        assert store.load_manifest(expected_layers=1) == tuple(versions)
        for change in ("duplicate", "approved", "hash", "count"):
            trial = json.loads(json.dumps(body))
            if change == "duplicate":
                trial["records"][-1] = trial["records"][0]
            if change == "approved":
                trial["quality_approved"] = True
            if change == "hash":
                trial["records"][0]["record_id"] = "c" * 64
            if change == "count":
                trial["records"].pop()
            write(trial)
            try:
                store.load_manifest(expected_layers=1)
            except (ValueError, FileNotFoundError):
                pass
            else:
                raise AssertionError("invalid manifest accepted: " + change)
        write(body)
        envelope = json.loads((store.root / "manifest.json").read_bytes())
        envelope["sha256"] = "0" * 64
        (store.root / "manifest.json").write_bytes(canonical(envelope))
        try:
            store.load_manifest(expected_layers=1)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid envelope hash accepted")
        print(
            json.dumps(
                dict(
                    status="PASS",
                    experts=384,
                    complete_manifest_roundtrip=True,
                    duplicate_rejected=True,
                    quality_approval_forgery_rejected=True,
                    missing_record_rejected=True,
                    incomplete_layer_rejected=True,
                    envelope_corruption_rejected=True,
                    scope="CPU synthetic manifest/provenance checks; no real-source or quality claim",
                )
            )
        )
    finally:
        store.close()
