"""Explicit experimental import of an external calibrated FP2S base.

This records release provenance separately from the server's own quantizer.
Registration is not quality approval. Immutable records contain only bounded
metadata and hashes; payloads remain in the original GGUF. Whole native-expert source hashes
must come from canonical source reads, never from these compact bytes.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import torch
from ds41_artifacts import (
    Artifact,
    ArtifactKey,
    SidecarStore,
    canonical,
    digest,
    valid_hash,
)
from ds41_compact_gguf import CompactHeader
from ds41_expert_versions import ExpertVersion
from ds41_mapped_weights import MappedFileBytes
from ds41_quantize import Fp2ExpertModule

RELEASE_CODEC = "rocmfp2s-lucebox-im1017-import-v1"


class ExternalCompactStore(SidecarStore):
    def __init__(self, root, *, release, source_identity, **kwargs):
        super().__init__(root, **kwargs)
        if not valid_hash(source_identity):
            raise ValueError("canonical source identity required")
        self.header = CompactHeader(release)
        self.source_identity = source_identity
        self.imports = self.root / "external"
        self.imports.mkdir(exist_ok=True)
        self.mapped_uploads = 0

    def load_manifest(self, *, expected_layers=40):
        if type(expected_layers) is not int or not 1 <= expected_layers <= 40:
            raise ValueError("bounded external layer count required")
        with (self.root / "manifest.json").open("rb") as stream:
            encoded = stream.read((16 << 20) + 1)
        if len(encoded) > 16 << 20:
            raise ValueError("external manifest exceeds bound")
        envelope = json.loads(encoded)
        body = envelope["manifest"]
        self.header.assert_unchanged()
        if (
            envelope["sha256"] != digest(canonical(body))
            or body["source_identity"] != self.source_identity
            or body["release"] != str(self.header.path.resolve())
            or body["release_fingerprint"] != list(self.header.fingerprint)
            or body["release_codec"] != RELEASE_CODEC
            or body["quality_approved"] is not False
            or len(body["records"]) != expected_layers * 384
        ):
            raise ValueError("external manifest provenance/count mismatch")
        versions = {}
        for item in body["records"]:
            ref = ExpertVersion(
                tuple(item["key"]), ArtifactKey(**item["artifact"]), item["record_id"]
            )
            if (
                ref.key in versions
                or ref.key[0] != "main"
                or not 0 <= ref.key[1] < expected_layers
                or not 0 <= ref.key[2] < 384
                or ref.artifact.codec != RELEASE_CODEC
                or ref.artifact.source_identity != self.source_identity
            ):
                raise ValueError("invalid external manifest expert")
            self._record(ref.artifact, ref.record_id)
            versions[ref.key] = ref
        return tuple(versions.values())

    def register(self, key, native_source_sha256):
        family, layer, expert = key
        if family != "main":
            raise ValueError("external release importer supports main experts only")
        artifact_key = ArtifactKey(
            self.source_identity, native_source_sha256, *key, RELEASE_CODEC
        )
        artifact_key.validate()
        parts = self.header.expert(layer, expert)
        shapes = {
            name: [p["shape"][0], p["shape"][1] * 32] for name, p in parts.items()
        }
        self.shapes_valid(shapes)
        for p in parts.values():
            values = torch.frombuffer(bytearray(p["data"]), dtype=torch.uint8).reshape(
                -1, 10
            )
            if bool(((values[:, 8:] & 127) == 127).any()):
                raise ValueError("invalid imported compact scale")
        record = dict(
            version=1,
            key=asdict(artifact_key),
            release=str(self.header.path.resolve()),
            fingerprint=list(self.header.fingerprint),
            quality_approved=False,
            parts={
                name: {k: v for k, v in p.items() if k != "data"}
                for name, p in parts.items()
            },
        )
        encoded = canonical(record)
        record_id = digest(encoded)
        self._atomic(self.imports / (record_id + ".json"), encoded, immutable=True)
        return ExpertVersion(tuple(key), artifact_key, record_id)

    def _record(self, key, record_id):
        if (
            key.codec != RELEASE_CODEC
            or key.source_identity != self.source_identity
            or not valid_hash(record_id)
        ):
            raise ValueError("external expert identity mismatch")
        path = self.imports / (record_id + ".json")
        with path.open("rb") as f:
            encoded = f.read(16385)
        if len(encoded) > 16384 or digest(encoded) != record_id:
            raise ValueError("invalid external record identity")
        record = json.loads(encoded)
        self.header.assert_unchanged()
        if (
            record["version"] != 1
            or record["key"] != asdict(key)
            or record["release"] != str(self.header.path.resolve())
            or record["fingerprint"] != list(self.header.fingerprint)
            or record["quality_approved"] is not False
        ):
            raise ValueError("external release provenance mismatch")
        layout = self.header.expert_layout(key.layer, key.expert)
        if set(record["parts"]) != set(layout):
            raise ValueError("external projection set mismatch")
        for name, item in layout.items():
            part = record["parts"][name]
            if (
                part["file_offset"] != item["file_offset"]
                or part["bytes"] != item["bytes"]
                or part["shape"] != list(item["shape"])
                or not valid_hash(part["sha256"])
            ):
                raise ValueError("external projection layout mismatch")
        return record

    def read_record(self, key, record_id):
        if key.codec != RELEASE_CODEC:
            return super().read_record(key, record_id)
        record = self._record(key, record_id)
        parts = self.header.expert(key.layer, key.expert)
        if any(parts[n]["sha256"] != p["sha256"] for n, p in record["parts"].items()):
            raise ValueError("external compact payload hash mismatch")
        shapes = {n: [p["shape"][0], p["shape"][1] * 32] for n, p in parts.items()}
        return Artifact(
            key, record_id, shapes, {n: p["data"] for n, p in parts.items()}
        )

    def upload_mapped(self, reference, shapes, ops, device):
        if reference.artifact.codec != RELEASE_CODEC:
            return None
        # Verify each immutable payload on admission before mapping it. These
        # bytes are temporary read staging, not a second resident expert copy.
        checked = self.read_record(reference.artifact, reference.record_id)
        if checked.shapes != shapes:
            raise ValueError("external compact shape differs from canonical source")
        del checked
        layout = self.header.expert_layout(*reference.key[1:])
        matrices = {}
        if torch.cuda.current_device() != device:
            raise ValueError("external mapping requires owning device")
        try:
            for name, part in layout.items():
                mapping = MappedFileBytes(
                    self.header.path, part["file_offset"], part["bytes"]
                )
                try:
                    matrices[name] = mapping.tensor(part["shape"])
                finally:
                    mapping.close()
            self.header.assert_unchanged()
            module = Fp2ExpertModule(matrices, ops, self.source_identity)
            module.codec = RELEASE_CODEC
            module.storage_placement = "host_mapped"
            self.mapped_uploads += 1
            return module
        except BaseException:
            # Final DLPack release conservatively synchronizes before unmapping.
            matrices.clear()
            raise

    def close(self):
        self.header.close()
