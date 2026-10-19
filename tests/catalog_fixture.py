"""Small native-format checkpoint with distinct bytes for every tensor."""
import json
import math
from pathlib import Path
import struct


def make_checkpoint(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = {'text_config': {'hidden_size': 64, 'moe_intermediate_size': 32,
                             'num_hidden_layers': 1, 'n_routed_experts': 2,
                             'num_nextn_predict_layers': 1, 'dspark_n_routed_experts': 1},
              'quantization_config': {'expert_dtype': 'fp4', 'weight_block_size': [32, 32]}}
    header, payload, expected = {}, bytearray(), {}
    def tensor(name, dtype, shape):
        size = math.prod(shape) * (2 if dtype == 'BF16' else 1)
        data = bytes((len(header) * 11 + i * 7) % 256 for i in range(size))
        lo = len(payload)
        payload.extend(data)
        header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [lo, len(payload)]}
        expected[name] = data
    for prefix, count in [('layers', 2), ('mtp', 1)]:
        for expert in range(count):
            for proj, out_dim, in_dim in [('w1', 32, 64), ('w2', 64, 32), ('w3', 32, 64)]:
                base = f'{prefix}.0.ffn.experts.{expert}.{proj}'
                tensor(base + '.weight', 'I8', [out_dim, in_dim // 2])
                tensor(base + '.scale', 'F8_E8M0', [out_dim, in_dim // 32])
    tensor('embed.weight', 'BF16', [8, 64])
    tensor('layers.0.attn.wkv.weight', 'F8_E4M3', [32, 64])
    tensor('layers.0.attn.wkv.scale', 'F8_E8M0', [1, 2])
    tensor('layers.0.engram.embed.weight', 'F8_E4M3', [4, 256])
    tensor('layers.0.engram.embed.scale', 'F8_E8M0', [4, 8])
    write_header(root, header, payload)
    (root / 'config.json').write_text(json.dumps(config))
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'weights.safetensors' for k in header}}))
    return header, payload, expected


def write_header(root, header, payload):
    raw = json.dumps(header, separators=(',', ':')).encode()
    (Path(root) / 'weights.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + payload)
