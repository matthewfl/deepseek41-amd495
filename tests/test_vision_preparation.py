"""Lossless export and durable publication checks; no model or GPU needed."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vision_checkpoint import tensor_shapes, plan_export, write_vision_gguf
from prepare_checkpoint import prepare_vision


def fixture(root):
    config = dict(model_type="deepseek_v41", image_token_id=31,
                  text_config=dict(hidden_size=16, vocab_size=32),
                  vision_config=dict(hidden_size=8, intermediate_size=12, patch_size=2,
                                     downsample_ratio=3, num_hidden_layers=2, num_attention_heads=2,
                                     max_image_tokens=1024, min_pixels=295936,
                                     rope_theta=10000, max_wh_ratio=None))
    payload, header, expected = bytearray(), {}, {}
    for i, (name, shape) in enumerate(tensor_shapes(config).items()):
        size = 2
        for dim in shape:
            size *= dim
        raw = bytes((j+i) % 256 for j in range(size))
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[len(payload), len(payload)+size])
        expected[name] = raw
        payload.extend(raw)
    raw = json.dumps(header).encode()
    (root / "weights.safetensors").write_bytes(struct.pack("<Q", len(raw))+raw+payload)
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={n:"weights.safetensors" for n in header})))
    return expected, header


def read_gguf(path):
    # Independent parser, including the tensor directory and payload offsets.
    with path.open("rb") as f:
        def unpack(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))
        def string():
            return f.read(unpack("<Q")[0]).decode()
        def value(t):
            if t == 4: return unpack("<I")[0]
            if t == 6: return unpack("<f")[0]
            if t == 8: return string()
            if t == 9:
                subtype, count = unpack("<IQ")
                return [value(subtype) for _ in range(count)]
            raise AssertionError(t)
        magic, version, nt, nk = unpack("<4sIQQ")
        assert (magic, version) == (b"GGUF", 3)
        metadata = {}
        for _ in range(nk):
            key = string()
            metadata[key] = value(unpack("<I")[0])
        tensors = {}
        for _ in range(nt):
            name = string()
            rank = unpack("<I")[0]
            dims = unpack("<"+"Q"*rank)
            typ, offset = unpack("<IQ")
            tensors[name] = (dims, typ, offset)
        start = (f.tell()+31)//32*32
        contents = {}
        for name, (dims, typ, offset) in tensors.items():
            assert typ == 30 and offset % 32 == 0
            size = 2
            for d in dims: size *= d
            f.seek(start+offset)
            contents[name] = f.read(size)
        return metadata, tensors, contents


class VisionPreparationTest(unittest.TestCase):
    def test_lossless_layout_metadata_and_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "checkpoint"
            root.mkdir()
            expected, header = fixture(root)
            state = Path(d) / "state"
            output = prepare_vision(root, state)
            metadata, tensors, contents = read_gguf(output)
            self.assertEqual(contents, expected)
            self.assertEqual(metadata["deepseek4.vision.schema_version"], 2)
            self.assertEqual(metadata["deepseek4.vision.image.sentinel_types"], "start,image,newline,end")
            self.assertEqual(metadata["deepseek4.vision.image.max_aspect_ratio"], 0)
            for name in tensors:
                self.assertEqual(tensors[name][0], tuple(reversed(header[name]["shape"])))
            original = output.stat()
            self.assertEqual(prepare_vision(root, state), output)
            self.assertEqual(output.stat(), original)
            (output.parent / "manifest.json").unlink()
            partial = output.with_name("vision.gguf.partial")
            output.rename(partial)
            self.assertEqual(prepare_vision(root, state), output)
            self.assertEqual(output.stat(), original)
            with output.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                prepare_vision(root, state)

    def test_invalid_headers(self):
        for kind in ("dtype", "shape", "missing", "escape", "truncated", "overlap"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                _, header = fixture(root)
                indexpath = root / "model.safetensors.index.json"
                index = json.loads(indexpath.read_text())
                names = list(header)
                if kind == "dtype": header[names[0]]["dtype"] = "F16"
                if kind == "shape": header[names[0]]["shape"] = [1]
                if kind == "missing": del index["weight_map"][names[0]]
                if kind == "escape": index["weight_map"][names[0]] = "../outside"
                if kind == "overlap": header[names[1]]["data_offsets"] = [0,16]
                if kind in ("dtype", "shape", "overlap"):
                    path = root / "weights.safetensors"
                    raw = path.read_bytes()
                    payload = raw[8+int.from_bytes(raw[:8], "little"):]
                    h = json.dumps(header).encode()
                    path.write_bytes(struct.pack("<Q",len(h))+h+payload)
                indexpath.write_text(json.dumps(index))
                if kind == "truncated":
                    path = root / "weights.safetensors"
                    path.write_bytes(path.read_bytes()[:-1])
                with self.assertRaises(ValueError): plan_export(root)

    def test_source_change_selects_new_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "checkpoint"
            root.mkdir()
            fixture(root)
            state = Path(d) / "state"
            old = prepare_vision(root, state)
            path = root / "weights.safetensors"
            with path.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"q")
            new = prepare_vision(root, state)
            self.assertNotEqual(old, new)
            self.assertTrue(old.exists())


if __name__ == "__main__": unittest.main()
