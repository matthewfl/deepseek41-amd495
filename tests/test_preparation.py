"""Preparation tests use tiny native-format tensors and the actual CPU converter."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_checkpoint import artifact_record, atomic_json, official_index, prepare
from build_catalog import build_catalog
from catalog_fixture import make_checkpoint


class PreparationTests(unittest.TestCase):
    def test_index_matches_validated_catalog_and_has_descriptor_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint"
            make_checkpoint(checkpoint)
            catalog = root / "catalog.sqlite"
            summary = build_catalog(checkpoint, catalog, "test-revision")
            index = official_index(catalog, checkpoint)
            self.assertEqual(index["source_identity"], summary["source_identity"])
            self.assertEqual(len(index["experts"]), 2)
            expert = index["experts"][0]
            self.assertEqual([p["slot"] for p in expert["parts"]], list(range(6)))
            self.assertEqual(expert["total_bytes"], sum(p["bytes"] for p in expert["parts"]))
            self.assertEqual(expert["parts"][0]["file_inode"], (checkpoint / "weights.safetensors").stat().st_ino)

    def test_reuse_requires_matching_published_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, state = root / "checkpoint", root / "state"
            make_checkpoint(checkpoint)
            def convert(command, check):
                output = Path(command[command.index("--output") + 1])
                output.write_bytes(b"GGUF" + bytes(64))
            with patch("prepare_checkpoint.build_metadata", return_value={}), patch("prepare_checkpoint.subprocess.run", side_effect=convert) as run:
                model, index = prepare(checkpoint, state, Path(sys.executable))
                self.assertTrue(index.is_file())
                self.assertEqual(prepare(checkpoint, state, Path(sys.executable)), (model, index))
                self.assertEqual(run.call_count, 1)
                manifest = model.parent / "manifest.json"
                receipt = json.loads(manifest.read_text())
                receipt.pop("recipe")
                atomic_json(Path(str(model) + ".completed.json"), receipt)
                manifest.unlink()
                self.assertEqual(prepare(checkpoint, state, Path(sys.executable)), (model, index))
                self.assertTrue(manifest.is_file())
                self.assertEqual(run.call_count, 1)
                model.write_bytes(b"GGUF" + bytes(65))
                with self.assertRaisesRegex(ValueError, "cached artifact changed"):
                    prepare(checkpoint, state, Path(sys.executable))

    def test_failed_conversion_does_not_publish_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_checkpoint(root / "checkpoint")
            with patch("prepare_checkpoint.build_metadata", return_value={}), patch("prepare_checkpoint.subprocess.run", side_effect=subprocess.CalledProcessError(1, "converter")):
                with self.assertRaises(subprocess.CalledProcessError):
                    prepare(root / "checkpoint", root / "state", Path(sys.executable))
            self.assertEqual(list((root / "state").rglob("manifest.json")), [])

    @unittest.skipUnless(os.environ.get("DS41_CONVERTER"), "converter not supplied")
    def test_actual_native_baseline_codec_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors, data = {}, bytearray()
            def add(name, dtype, shape, payload):
                start = len(data)
                data.extend(payload)
                tensors[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
            for leaf in ("w1", "w2", "w3"):
                prefix = "layers.0.ffn.experts.0." + leaf
                add(prefix + ".weight", "I8", [256, 128], bytes([0x21]) * (256 * 128))
                add(prefix + ".scale", "F8_E8M0", [256, 8], bytes([127]) * (256 * 8))
            add("embed.weight", "BF16", [4, 256], bytes([0, 63]) * (4 * 256))
            add("head.weight", "F8_E4M3", [4, 256], bytes([0x38]) * (4 * 256))
            add("head.scale", "F8_E8M0", [1, 8], bytes([127]) * 8)
            add("norm.weight", "BF16", [256], bytes([0, 63]) * 256)
            add("layers.0.engram.embed.weight", "F8_E4M3", [2, 256], bytes([0x38]) * 512)
            add("layers.0.engram.embed.scale", "F8_E8M0", [2, 8], bytes([127]) * 16)
            header = json.dumps(tensors).encode()
            (root / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "weights.safetensors" for k in tensors}}))
            (root / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 1, "n_routed_experts": 1}}))
            (root / "tokenizer.json").write_text("{}")
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"general.architecture": "deepseek41", "general.alignment": 16384}))
            output = root / "out.gguf"
            command = [os.environ["DS41_CONVERTER"], "--input", str(root), "--output", str(output),
                       "--metadata", str(metadata), "--adaptive-baseline", "--absmax-only", "--threads", "2"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads(Path(str(output) + ".completed.json").read_text())
            self.assertEqual(receipt["artifact"], artifact_record(output))
            expected = output.read_bytes()
            # These source bytes must stay intact: BF16 embedding, row264
            # Engram FP8+scales, and exact native FP8 head codes/scales.
            self.assertIn(bytes([0, 63]) * (4 * 256), expected)
            self.assertIn((bytes([0x38]) * 256 + bytes([127]) * 8) * 2, expected)
            self.assertIn((bytes([127]) * 8 + bytes([0x38]) * 256) * 4, expected)
            # Recreate interruption after exactly one complete tensor. The
            # converter must reuse the first payload and regenerate the tail.
            partial = Path(str(output) + ".partial")
            output.rename(partial)
            Path(str(partial) + ".progress").write_text('{"completed":1}')
            run = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertIn("[resume] reusing 1/7", run.stderr)
            self.assertEqual(output.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
