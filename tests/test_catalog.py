import importlib.util
import json
import sqlite3
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from catalog_fixture import make_checkpoint, write_header
spec = importlib.util.spec_from_file_location('catalog', Path(__file__).parents[1] / 'tools/build_catalog.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'weights'
        self.header, self.payload, self.expected = make_checkpoint(self.root)
        self.output = self.base / 'catalog.sqlite'

    def build(self, **kwargs):
        return catalog.build_catalog(self.root, self.output, 'test-revision', **kwargs)

    def rewrite(self):
        write_header(self.root, self.header, self.payload)

    def test_all_ranges_and_native_representations(self):
        summary = self.build()
        self.assertEqual((summary['main_experts'], summary['mtp_experts']), (2, 1))
        with sqlite3.connect(self.output) as db:
            for name, offset, size, dtype in db.execute('SELECT name,offset,bytes,dtype FROM tensors'):
                with (self.root / 'weights.safetensors').open('rb') as f:
                    f.seek(offset)
                    self.assertEqual(f.read(size), self.expected[name])
                self.assertEqual(dtype, self.header[name]['dtype'])
            self.assertEqual(db.execute('SELECT COUNT(*) FROM expert_parts').fetchone()[0], 18)
        self.assertFalse(summary['source_payload_read'])
        with self.assertRaises(FileExistsError):
            self.build()

    def test_invalid_scale_dtype(self):
        self.header['layers.0.ffn.experts.0.w1.scale']['dtype'] = 'F8_E4M3'
        self.rewrite()
        with self.assertRaisesRegex(ValueError, 'FP4'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_missing_expert(self):
        del self.header['layers.0.ffn.experts.1.w2.weight']
        self.rewrite()
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.build()

    def test_fp8_scale_shape(self):
        self.header['layers.0.attn.wkv.scale']['shape'] = [2, 1]
        self.rewrite()
        with self.assertRaisesRegex(ValueError, 'FP8 scale'):
            self.build()

    def test_truncated_payload(self):
        self.rewrite()
        path = self.root / 'weights.safetensors'
        with path.open('r+b') as f:
            f.truncate(path.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, 'bounds'):
            self.build()

    def test_overlapping_payloads(self):
        a = self.header['layers.0.ffn.experts.0.w1.weight']
        b = self.header['layers.0.ffn.experts.0.w3.weight']
        b['data_offsets'] = a['data_offsets'].copy()
        self.rewrite()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.build()

    def test_duplicate_json(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            catalog.decode_json('{"x":1,"x":2}')

    def test_path_traversal(self):
        index = self.root / 'model.safetensors.index.json'
        obj = json.loads(index.read_text())
        obj['weight_map'] = {k: '../weights/weights.safetensors' for k in obj['weight_map']}
        index.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            self.build()

    def test_header_length_limit(self):
        (self.root / 'weights.safetensors').write_bytes(struct.pack('<Q', 2**40))
        with self.assertRaisesRegex(ValueError, 'header length'):
            self.build()

    def test_failed_replacement_preserves_catalog(self):
        self.build()
        original = self.output.read_bytes()
        self.header['layers.0.ffn.experts.0.w1.weight']['shape'] = [64, 16]
        self.rewrite()
        with self.assertRaisesRegex(ValueError, 'FP4'):
            self.build(replace=True)
        self.assertEqual(original, self.output.read_bytes())

    def test_identity_stable_and_revision_sensitive(self):
        first = self.build()
        second = self.build(replace=True)
        self.assertEqual(first['source_identity'], second['source_identity'])
        third = catalog.build_catalog(self.root, self.output, 'another-revision', replace=True)
        self.assertNotEqual(first['source_identity'], third['source_identity'])


if __name__ == '__main__':
    unittest.main()
