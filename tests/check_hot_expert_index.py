"""CPU metadata/provenance and opened source descriptor lifetime checks."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from catalog_fixture import make_checkpoint
from ds41_hot_index import export_ranges, ValidatedRange, _builder


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        _, _, self.expected = make_checkpoint(self.source)
        self.catalog = self.root / "catalog.sqlite"
        _builder.build_catalog(self.source, self.catalog, "fixture-revision")
        self.index = export_ranges(self.catalog, [("main", 0, 1)])

    def tearDown(self):
        self.temp.cleanup()

    def test_metadata_geometry_order_and_bounded_read(self):
        self.assertFalse(self.index["payload_read"])
        self.assertEqual(
            self.index["component_order"],
            ["w1.weight", "w3.weight", "w2.weight", "w1.scale", "w3.scale", "w2.scale"],
        )
        for part in self.index["experts"][0]["parts"]:
            with ValidatedRange(part) as source:
                data, digest = source.read()
                self.assertEqual(data, self.expected[part["tensor"]])
                self.assertEqual(len(digest), 64)
            with self.assertRaises(RuntimeError):
                source.check()

    def test_identity_and_catalog_tamper_rejected(self):
        with self.assertRaises(ValueError):
            export_ranges(
                self.catalog, [("main", 0, 1)], expected_source_identity="0" * 64
            )
        with sqlite3.connect(self.catalog) as db:
            db.execute(
                "UPDATE tensors SET offset=offset+1 WHERE name=?",
                ("layers.0.ffn.experts.1.w1.weight",),
            )
            db.commit()
        with self.assertRaises(ValueError):
            export_ranges(self.catalog, [("main", 0, 1)])

    def test_open_descriptor_retains_original_replaced_path(self):
        part = self.index["experts"][0]["parts"][0]
        with ValidatedRange(part) as original:
            path = Path(part["path"])
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(path.read_bytes())
            os.replace(replacement, path)
            data, _ = original.read()
            self.assertEqual(data, self.expected[part["tensor"]])
            with self.assertRaises(ValueError):
                ValidatedRange(part)

    def test_mutation_and_out_of_bounds_rejected(self):
        part = self.index["experts"][0]["parts"][0]
        bad = dict(part, bytes=33 << 20)
        with self.assertRaises(ValueError):
            ValidatedRange(bad)
        with ValidatedRange(part) as source:
            with Path(part["path"]).open("r+b") as out:
                out.seek(part["offset"])
                out.write(b"x")
                out.flush()
                os.fsync(out.fileno())
            with self.assertRaises(ValueError):
                source.read()

    def test_tampered_header_hash_and_duplicate_selection(self):
        part = self.index["experts"][0]["parts"][0]
        with self.assertRaises(ValueError):
            ValidatedRange(dict(part, header_sha256="0" * 64))
        with self.assertRaises(ValueError):
            export_ranges(self.catalog, [("main", 0, 1)] * 2)


if __name__ == "__main__":
    unittest.main()
