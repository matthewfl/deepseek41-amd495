"""Exercise the real file migration, crash recovery and immutable payload guard."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_checkpoint import atomic_json, artifact_record
from repair_compression_metadata import repair_main_metadata


def string(value):
    data = value.encode()
    return struct.pack('<Q', len(data)) + data


class RepairTests(unittest.TestCase):
    def fixture(self, root):
        checkpoint, target = root / 'checkpoint', root / 'prepared'
        checkpoint.mkdir(); target.mkdir()
        config = {'text_config': {'num_hidden_layers': 2, 'num_nextn_predict_layers': 1,
                                 'compress_ratios': [0, 2, 0]}}
        atomic_json(checkpoint / 'config.json', config)
        atomic_json(target / 'metadata.json', {'deepseek41.config': json.dumps(config),
                                             'deepseek41.compress_ratios': [0, 2, 0]})
        header = b'GGUF' + struct.pack('<IQQ', 3, 1, 2)
        header += string('general.alignment') + struct.pack('<II', 4, 4096)
        header += string('deepseek41.compress_ratios') + struct.pack('<IIQIII', 9, 4, 3, 0, 2, 0)
        header += string('weight') + struct.pack('<IQIQ', 1, 16, 0, 0)
        model = target / 'model.gguf'
        model.write_bytes(header + bytes(4096 - len(header)) + bytes(range(64)))
        receipt = dict(schema=1, source_identity='identity', artifact=artifact_record(model))
        atomic_json(Path(str(model)+'.completed.json'), receipt)
        atomic_json(target/'manifest.json', dict(receipt, recipe='recipe', source_fingerprint='source'))
        return checkpoint, target, model

    def test_payload_and_descriptors_unchanged_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, target, model = self.fixture(Path(tmp))
            original = model.read_bytes()
            original_json = atomic_json
            def crash(path, value):
                if path.name == 'metadata.json':
                    raise RuntimeError('interrupted after durable header')
                original_json(path, value)
            with self.assertRaises(RuntimeError):
                repair_main_metadata(checkpoint, target, 'identity', 'recipe', 'source', crash, artifact_record)
            self.assertTrue((target/'compression-repair.json').exists())
            repair_main_metadata(checkpoint, target, 'identity', 'recipe', 'source', atomic_json, artifact_record)
            result = model.read_bytes()
            self.assertEqual(result[4096:], original[4096:])
            descriptor = string('weight') + struct.pack('<IQIQ', 1, 16, 0, 0)
            self.assertIn(descriptor, result[:4096])
            self.assertEqual(json.loads((target/'metadata.json').read_text())['deepseek41.compress_ratios'], [0, 2])
            self.assertEqual(json.loads((target/'manifest.json').read_text())['artifact'], artifact_record(model))
            before = model.stat().st_mtime_ns
            repair_main_metadata(checkpoint, target, 'identity', 'recipe', 'source', atomic_json, artifact_record)
            self.assertEqual(model.stat().st_mtime_ns, before)

    def test_changed_completed_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, target, model = self.fixture(Path(tmp))
            with model.open('r+b') as stream:
                stream.seek(4096); stream.write(b'x')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                repair_main_metadata(checkpoint, target, 'identity', 'recipe', 'source', atomic_json, artifact_record)
            self.assertFalse((target/'compression-repair.json').exists())

if __name__ == '__main__':
    unittest.main()
