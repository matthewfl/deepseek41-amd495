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
from prepare_checkpoint import artifact_record, atomic_json, official_index, prepare, prepare_draft
from build_catalog import build_catalog
from catalog_fixture import make_checkpoint
from checkpoint_metadata import main_compress_ratios


class PreparationTests(unittest.TestCase):
    def test_main_compression_metadata_excludes_predictor_tail(self):
        text = {"num_hidden_layers": 4, "num_nextn_predict_layers": 3,
                "compress_ratios": [0, 0, 2, 1, 0, 0, 0]}
        self.assertEqual(main_compress_ratios(text), [0, 0, 2, 1])
        self.assertEqual(len(text["compress_ratios"]), 7)
        text["compress_ratios"] = [0, 0, 2, 1]
        self.assertEqual(main_compress_ratios(text), [0, 0, 2, 1])
        text["compress_ratios"] = [0, 0, 2]
        with self.assertRaises(ValueError):
            main_compress_ratios(text)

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
                metadata = json.loads(Path(command[command.index("--metadata") + 1]).read_text())
                atomic_json(Path(str(output) + ".completed.json"), {
                    "schema": 1, "source_identity": metadata["general.source.identity"],
                    "artifact": artifact_record(output)})
            with patch("prepare_checkpoint.build_metadata", side_effect=lambda root, identity: {"general.source.identity": identity}), patch("prepare_checkpoint.subprocess.run", side_effect=convert) as run:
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

    def test_mtp_preparation_is_a_separate_native_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, state = root / "checkpoint", root / "state"
            make_checkpoint(checkpoint)
            def convert(command, check):
                self.assertIn("--draft", command)
                self.assertNotIn("--adaptive-baseline", command)
                output = Path(command[command.index("--output") + 1])
                output.write_bytes(b"GGUF" + bytes(64))
                metadata = json.loads(Path(command[command.index("--metadata") + 1]).read_text())
                atomic_json(Path(str(output) + ".completed.json"), {
                    "schema": 1, "source_identity": metadata["general.source.identity"],
                    "artifact": artifact_record(output)})
            with patch("prepare_checkpoint.build_draft_metadata", side_effect=lambda root, identity: {"general.source.identity": identity}), patch("prepare_checkpoint.subprocess.run", side_effect=convert) as run:
                model = prepare_draft(checkpoint, state, Path(sys.executable))
                self.assertEqual(model.parent.name, "ds41-mtp-native-v1")
                self.assertEqual(list((state / "prepared").rglob("model.gguf")), [model])
                self.assertEqual(prepare_draft(checkpoint, state, Path(sys.executable)), model)
                self.assertEqual(run.call_count, 1)

    def test_different_payload_with_identical_headers_gets_a_different_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, state = root / "checkpoint", root / "state"
            make_checkpoint(checkpoint)
            def convert(command, check):
                output = Path(command[command.index("--output") + 1])
                output.write_bytes(b"GGUF" + bytes(64))
                metadata = json.loads(Path(command[command.index("--metadata") + 1]).read_text())
                atomic_json(Path(str(output) + ".completed.json"), {
                    "schema": 1, "source_identity": metadata["general.source.identity"],
                    "artifact": artifact_record(output)})
            with patch("prepare_checkpoint.build_metadata", side_effect=lambda root, identity: {"general.source.identity": identity}), patch("prepare_checkpoint.subprocess.run", side_effect=convert) as run:
                first, _ = prepare(checkpoint, state, Path(sys.executable))
                shard = checkpoint / "weights.safetensors"
                old_stat = shard.stat()
                with shard.open("r+b") as stream:
                    stream.seek(-1, 2)
                    previous = stream.read(1)
                    stream.seek(-1, 2)
                    stream.write(bytes([previous[0] ^ 1]))
                os.utime(shard, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1000000))
                second, _ = prepare(checkpoint, state, Path(sys.executable))
                self.assertNotEqual(first, second)
                old = json.loads((first.parent / "manifest.json").read_text())
                new = json.loads((second.parent / "manifest.json").read_text())
                self.assertEqual(old["source_identity"], new["source_identity"])
                self.assertNotEqual(old["source_fingerprint"], new["source_fingerprint"])
                self.assertEqual(prepare(checkpoint, state, Path(sys.executable))[0], second)
                self.assertEqual(run.call_count, 2)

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
            add("head.weight", "F8_E4M3", [64, 256], bytes([0x38]) * (64 * 256))
            add("head.scale", "F8_E8M0", [2, 8], bytes(range(120, 136)))
            add("norm.weight", "BF16", [256], bytes([0, 63]) * 256)
            add("layers.0.engram.embed.weight", "F8_E4M3", [2, 256], bytes([0x38]) * 256 + bytes([0x40]) * 256)
            add("layers.0.engram.embed.scale", "F8_E8M0", [2, 8], bytes([127]) * 8 + bytes([128]) * 8)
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
            self.assertIn(bytes([0x38]) * 256 + bytes([127]) * 8 + bytes([0x40]) * 256 + bytes([128]) * 8, expected)
            self.assertIn((bytes(range(120, 128)) + bytes([0x38]) * 256) * 32 +
                          (bytes(range(128, 136)) + bytes([0x38]) * 256) * 32, expected)
            # Recreate interruption after exactly one complete tensor. The
            # converter must reuse the first payload and regenerate the tail.
            partial = Path(str(output) + ".partial")
            output.rename(partial)
            Path(str(partial) + ".progress").write_text('{"completed":1}')
            run = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertIn("[resume] reusing 1/7", run.stderr)
            self.assertEqual(output.read_bytes(), expected)
            # Invalid official numerical payload must fail before final
            # publication even when its header and byte bounds are valid.
            invalid = root / "invalid.gguf"
            offset = tensors["layers.0.engram.embed.scale"]["data_offsets"][0]
            with (root / "weights.safetensors").open("r+b") as shard:
                shard.seek(8 + len(header) + offset)
                shard.write(bytes([255]))
            failed_command = command.copy()
            failed_command[failed_command.index("--output") + 1] = str(invalid)
            failed = subprocess.run(failed_command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("nonfinite official Engram", failed.stderr)
            self.assertFalse(invalid.exists())

    @unittest.skipUnless(os.environ.get("DS41_CONVERTER"), "converter not supplied")
    def test_mtp_preserves_official_fp4_and_does_not_copy_main_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors, data = {}, bytearray()
            def add(name, dtype, shape, payload):
                start = len(data)
                data.extend(payload)
                tensors[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
            for leaf in ("w1", "w2", "w3"):
                prefix = "mtp.0.ffn.experts.0." + leaf
                # Consecutive nibble positions0..15 exercise the MXFP4
                # half-block permutation rather than an all-equal shortcut.
                pattern = bytes(range(0x10, 0x100, 0x22)) * 2
                add(prefix + ".weight", "I8", [256, 128], pattern * (256 * 8))
                add(prefix + ".scale", "F8_E8M0", [256, 8], bytes([127]) * (256 * 8))
            matrix_names = ["attn_norm.weight", "attn.wq_a.weight", "attn.q_norm.weight",
                            "attn.wq_b.weight", "attn.wkv.weight", "attn.kv_norm.weight",
                            "attn.wo_a.weight", "attn.wo_b.weight", "ffn_norm.weight",
                            "ffn.gate.weight", "ffn.shared_experts.w1.weight",
                            "ffn.shared_experts.w2.weight", "ffn.shared_experts.w3.weight",
                            "main_proj.weight", "main_norm.weight", "norm.weight",
                            "markov_head.embed.weight", "markov_head.head.weight", "confidence_head.proj.weight"]
            for name in matrix_names:
                add("mtp.0." + name, "BF16", [256, 256], bytes([0x80, 0x3f]) * (256 * 256))
            for name in ["attn.attn_sink", "hc_attn_fn", "hc_attn_scale", "hc_attn_base",
                         "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn.gate.bias"]:
                add("mtp.0." + name, "F32", [1], struct.pack("<f", 1.0))
            # A main-model tensor exists but must not appear in the draft.
            add("embed.weight", "BF16", [4, 256], bytes([0, 63]) * (4 * 256))
            header = json.dumps(tensors).encode()
            (root / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "weights.safetensors" for k in tensors}}))
            (root / "config.json").write_text(json.dumps({"text_config": {"num_nextn_predict_layers": 1, "dspark_n_routed_experts": 1}}))
            (root / "tokenizer.json").write_text("{}")
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"general.architecture": "deepseek41-dflash-draft", "general.alignment": 16384}))
            output = root / "draft.gguf"
            command = [os.environ["DS41_CONVERTER"], "--input", str(root), "--output", str(output),
                       "--metadata", str(metadata), "--draft", "--absmax-only", "--threads", "1"]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = output.read_bytes()
            self.assertIn(b"deepseek41-dflash-draft", result)
            self.assertIn(b"dflash.dspark.confidence.bias", result)
            self.assertNotIn(b"token_embd.weight", result)
            # Original nibble values are[0..15,0..15], so MXFP4 pairs
            # j and j+16 into equal low/high nibbles after the original scale.
            self.assertIn(bytes([127]) + bytes(i | (i << 4) for i in range(16)), result)


if __name__ == "__main__":
    unittest.main()
