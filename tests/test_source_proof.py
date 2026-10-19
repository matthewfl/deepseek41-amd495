"""Metadata guards invalidate reused payload verification without claiming to hash data."""

import hashlib
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest
from ds41_artifacts import canonical
from ds41_source_proof import capture_source_state, proof_bytes, proof_matches


class SourceProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.weight = self.root / "part.safetensors"
        self.header = b'{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
        self.weight.write_bytes(
            struct.pack("<Q", len(self.header)) + self.header + b"\0\0"
        )
        self.initial = self.weight.stat()
        self.catalog = self.root / "catalog.sqlite"
        with sqlite3.connect(self.catalog) as db:
            db.execute("create table metadata(key text,value text)")
            db.executemany(
                "insert into metadata values(?,?)",
                [("source_root", str(self.root)), ("source_identity", "a" * 64)],
            )
            db.execute(
                "create table shards(name text,bytes integer,mtime_ns integer,data_start integer,header_sha256 text)"
            )
            db.execute(
                "insert into shards values(?,?,?,?,?)",
                (
                    "part.safetensors",
                    self.initial.st_size,
                    self.initial.st_mtime_ns,
                    8 + len(self.header),
                    hashlib.sha256(self.header).hexdigest(),
                ),
            )
        self.proof = self.root / "proof.json"

    def tearDown(self):
        self.temp.cleanup()

    def stamp(self):
        state = capture_source_state(self.catalog)
        self.proof.write_bytes(proof_bytes(state, state, "b" * 64, 1))
        return state

    def reset_mtime(self):
        os.utime(self.weight, ns=(self.initial.st_atime_ns, self.initial.st_mtime_ns))

    def test_unchanged_state_and_wrong_manifest(self):
        state = self.stamp()
        self.assertTrue(
            proof_matches(self.proof, capture_source_state(self.catalog), "b" * 64, 1)
        )
        self.assertFalse(proof_matches(self.proof, state, "c" * 64, 1))
        self.assertFalse(proof_matches(self.proof, state, "b" * 64, 2))

    def test_payload_edit_with_restored_mtime_invalidates_proof(self):
        before = self.stamp()
        with self.weight.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\xff")
        self.reset_mtime()
        after = capture_source_state(self.catalog)
        self.assertNotEqual(before, after)
        self.assertFalse(proof_matches(self.proof, after, "b" * 64, 1))
        with self.assertRaises(ValueError):
            proof_bytes(before, after, "b" * 64, 1)

    def test_replacement_with_same_contents_and_mtime_invalidates(self):
        self.stamp()
        replacement = self.root / "replacement"
        replacement.write_bytes(self.weight.read_bytes())
        os.utime(replacement, ns=(self.initial.st_atime_ns, self.initial.st_mtime_ns))
        replacement.replace(self.weight)
        self.assertFalse(
            proof_matches(self.proof, capture_source_state(self.catalog), "b" * 64, 1)
        )

    def test_corrupt_header_rejected_even_with_restored_mtime(self):
        self.stamp()
        with self.weight.open("r+b") as f:
            f.seek(8)
            f.write(b"!")
        self.reset_mtime()
        with self.assertRaisesRegex(ValueError, "header hash"):
            capture_source_state(self.catalog)

    def test_bad_cache_cannot_certify_source(self):
        state = self.stamp()
        self.proof.write_bytes(canonical({"sha256": "0" * 64, "proof": {}}))
        self.assertFalse(proof_matches(self.proof, state, "b" * 64, 1))
        self.proof.write_bytes(b"not json")
        self.assertFalse(proof_matches(self.proof, state, "b" * 64, 1))

    def test_path_escape_rejected(self):
        with sqlite3.connect(self.catalog) as db:
            db.execute("update shards set name='../outside'")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            capture_source_state(self.catalog)


if __name__ == "__main__":
    unittest.main()
