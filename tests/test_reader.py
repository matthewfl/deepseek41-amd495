import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).parent))
from catalog_fixture import make_checkpoint
spec = importlib.util.spec_from_file_location('catalog', Path(__file__).parents[1] / 'tools/build_catalog.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


@unittest.skipUnless(os.environ.get('DS41_PROBE'), 'C++ probe path required')
class NativeReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'weights'
        _, _, self.expected = make_checkpoint(self.root)
        self.db = self.base / 'catalog.sqlite'
        catalog.build_catalog(self.root, self.db, 'fixture')

    def run_probe(self, family='main', layer=0, expert=0, repeat=2):
        return subprocess.run([os.environ['DS41_PROBE'], str(self.db), family,
                               str(layer), str(expert), str(repeat)],
                              capture_output=True, text=True, timeout=15)

    def test_main_and_mtp_golden_bytes(self):
        for family, expert in [('main', 0), ('main', 1), ('mtp', 0)]:
            prefix = 'layers' if family == 'main' else 'mtp'
            expected = b''.join(self.expected[f'{prefix}.0.ffn.experts.{expert}.{proj}.{kind}']
                                for proj in ('w1', 'w2', 'w3') for kind in ('weight', 'scale'))
            run = self.run_probe(family, expert=expert)
            self.assertEqual(run.returncode, 0, run.stderr)
            rows = [json.loads(line) for line in run.stdout.splitlines()]
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row['sha256'], hashlib.sha256(expected).hexdigest())
                self.assertEqual(row['bytes'], len(expected))
                self.assertEqual(row['parts'], 6)

    def test_unknown_expert(self):
        run = self.run_probe(expert=2)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('exactly six', run.stderr)

    def test_stale_shard(self):
        source = self.root / 'weights.safetensors'
        st = source.stat()
        os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        run = self.run_probe()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('changed', run.stderr)

    def test_truncated_shard(self):
        source = self.root / 'weights.safetensors'
        with source.open('r+b') as f:
            f.truncate(source.stat().st_size - 1)
        self.assertNotEqual(self.run_probe().returncode, 0)

    def test_corrupt_catalog_bounds(self):
        with sqlite3.connect(self.db) as db:
            db.execute('UPDATE tensors SET offset=9223372036854775807 WHERE name=?',
                       ('layers.0.ffn.experts.0.w1.weight',))
        run = self.run_probe()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('outside', run.stderr)

    def test_path_traversal(self):
        with sqlite3.connect(self.db) as db:
            db.execute("UPDATE shards SET name='../weights/weights.safetensors'")
            db.execute("UPDATE tensors SET shard='../weights/weights.safetensors'")
        run = self.run_probe()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('traversal', run.stderr)

    def test_changed_header_even_with_restored_mtime(self):
        source = self.root / 'weights.safetensors'
        st = source.stat()
        with source.open('r+b') as f:
            f.seek(20)
            original = f.read(1)
            f.seek(20)
            f.write(bytes([original[0] ^ 1]))
        os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns))
        run = self.run_probe()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('header hash', run.stderr)

    def tensor_probe(self, name, offset=0, size=0):
        return subprocess.run([os.environ['DS41_TENSOR_PROBE'], str(self.db),
                               name, str(offset), str(size)], capture_output=True,
                               text=True, timeout=15)

    def test_tensor_full_and_slices(self):
        name='layers.0.ffn.experts.0.w1.weight'
        data=self.expected[name]
        for offset,size in [(0,0),(1,5),(len(data)-1,1),(len(data),0)]:
            run=self.tensor_probe(name,offset,size)
            self.assertEqual(run.returncode,0,run.stderr)
            result=json.loads(run.stdout)
            expected=data[offset:offset+size] if size else data[offset:]
            self.assertEqual(result['sha256'],hashlib.sha256(expected).hexdigest())
            self.assertEqual(result['bytes'],len(expected))
            self.assertEqual(result['tensor_bytes'],len(data))
            self.assertEqual(result['offset'],offset)

    def test_tensor_invalid_ranges_and_unknown(self):
        name='layers.0.ffn.experts.0.w1.weight'
        for offset,size in [(len(self.expected[name])+1,0),(1,len(self.expected[name])),(0,2**63)]:
            self.assertNotEqual(self.tensor_probe(name,offset,size).returncode,0)
        self.assertNotEqual(self.tensor_probe('absent').returncode,0)

    def test_tensor_corrupt_bounds(self):
        name='layers.0.ffn.experts.0.w1.weight'
        with sqlite3.connect(self.db) as db:
            db.execute('UPDATE tensors SET offset=9223372036854775807 WHERE name=?',(name,))
        self.assertNotEqual(self.tensor_probe(name).returncode,0)

    def test_concurrent_shared_store(self):
        result = subprocess.run([os.environ['DS41_CONCURRENT_TEST'], str(self.db)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'PASS')


if __name__ == '__main__':
    unittest.main()
