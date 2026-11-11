#!/usr/bin/env python3
"""Bounded synthetic numerical qualification; no engine or serving change."""
import argparse
import hashlib
import json
import re
import ctypes as C
from pathlib import Path

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from compile_triton_iq2_gu import decode_probe, fused_gu


class Hip:
    def __init__(self):
        self.lib = C.CDLL('/opt/rocm/lib/libamdhip64.so')
        self.allocations = []
        self.modules = []
        self.events = []
        self.call('hipInit', 0)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f'{name}: HIP error {rc}')

    def upload(self, array):
        array = np.ascontiguousarray(array)
        pointer = C.c_void_p()
        self.call('hipMalloc', C.byref(pointer), C.c_size_t(array.nbytes))
        self.allocations.append(pointer)
        self.call('hipMemcpy', pointer, C.c_void_p(array.ctypes.data), C.c_size_t(array.nbytes), 1)
        return pointer

    def read(self, pointer, shape, dtype):
        array = np.empty(shape, dtype=dtype)
        self.call('hipMemcpy', C.c_void_p(array.ctypes.data), pointer, C.c_size_t(array.nbytes), 2)
        return array

    def kernel(self, function, signature, constants, stages):
        compiled = triton.compile(ASTSource(function, signature, constants),
            target=GPUTarget('hip', 'gfx1151', 32),
            options={'num_warps': 8, 'num_stages': stages, 'enable_fp_fusion': False})
        binary = C.create_string_buffer(compiled.asm['hsaco'])
        module, kernel = C.c_void_p(), C.c_void_p()
        self.call('hipModuleLoadData', C.byref(module), binary)
        self.modules.append(module)
        self.call('hipModuleGetFunction', C.byref(kernel), module, compiled.metadata.name.encode())

        def launch(grid, *pointers):
            # Triton includes global/profile scratch pointers even when size=0.
            values = [C.c_void_p(p.value) for p in pointers] + [C.c_void_p(), C.c_void_p()]
            params = (C.c_void_p * len(values))(*[C.cast(C.byref(x), C.c_void_p) for x in values])
            self.call('hipModuleLaunchKernel', kernel, *grid, 256, 1, 1,
                      compiled.metadata.shared, C.c_void_p(), params, C.c_void_p())
        launch.metadata = compiled.metadata._asdict()
        launch.assembly = compiled.asm["amdgcn"]
        launch.module_sha256 = hashlib.sha256(compiled.asm["hsaco"]).hexdigest()
        return launch

    def event(self):
        event = C.c_void_p()
        self.call('hipEventCreate', C.byref(event))
        self.events.append(event)
        return event

    def close(self):
        self.call('hipDeviceSynchronize')
        for event in self.events:
            self.call('hipEventDestroy', event)
        for module in self.modules:
            self.call('hipModuleUnload', module)
        for pointer in self.allocations:
            self.call('hipFree', pointer)


def bf16_bits(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_float(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def make_fixture(m, n, k, seed=721):
    rng = np.random.default_rng(seed)
    header_path = Path(__file__).resolve().parents[1] / 'runtime/deps/llama.cpp/ggml/src/ggml-common.h'
    header = header_path.read_text()

    def table(name, count, dtype):
        match = re.search(r'GGML_TABLE_BEGIN\([^\n]*, ' + name + r', \d+\)(.*?)GGML_TABLE_END', header, re.S)
        values = [int(x, 0) for x in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b', match.group(1))]
        assert len(values) == count
        return np.array(values, dtype=dtype)

    grid = table('iq2xxs_grid', 256, np.uint64)
    signs = table('ksigns_iq2xs', 128, np.uint8)
    q = rng.integers(0, 256, (2, m, k // 256, 66), dtype=np.uint8)
    scales = (rng.uniform(.0001, .001, q.shape[:-1])).astype(np.float16)
    q[..., :2] = scales.view(np.uint8).reshape(*scales.shape, 2)
    # Independent broadcast CPU expression from the original 66-byte format.
    words = q[..., 2:].copy().view('<u2').reshape(2, m, k // 256, 8, 4).astype(np.uint32)
    a = words[..., 0] | (words[..., 1] << 16)
    c = words[..., 2] | (words[..., 3] << 16)
    decoded = np.empty((2, m, k // 256, 8, 4, 8), np.float32)
    d = scales.astype(np.float32)[..., None] * (.5 + (c >> 28).astype(np.float32)) * np.float32(.25)
    for lane in range(4):
        gr = grid[(a >> (lane * 8)) & 255]
        si = signs[(c >> (lane * 7)) & 127]
        for elem in range(8):
            mag = ((gr >> np.uint64(elem * 8)) & np.uint64(255)).astype(np.float32)
            decoded[..., lane, elem] = d * mag * np.where(si & (1 << elem), np.float32(-1), np.float32(1))
    wb = bf16_bits(decoded.reshape(2, m, k))
    w = bf16_float(wb)
    xb = bf16_bits(rng.uniform(-.125, .125, (n, k)).astype(np.float32))
    x = bf16_float(xb)
    g = x @ w[0].T
    u = x @ w[1].T
    g = np.minimum(g, np.float32(10))
    u = np.clip(u, -10, 10)
    reference = bf16_float(bf16_bits((g / (1 + np.exp(-g))) * u))

    return grid, signs, q, wb, w, xb, x, reference, header_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    m, n, k = 2304, 128, 5120
    rng = np.random.default_rng(721)
    grid, signs, q, wb, w, xb, x, reference, header_path = make_fixture(m, n, k)

    hip = Hip()
    qg, qu = hip.upload(q[0].ravel()), hip.upload(q[1].ravel())
    gg, ss = hip.upload(grid), hip.upload(signs)
    xx = hip.upload(xb)
    yy = hip.upload(np.full((n, m), 0x7fc1, np.uint16))
    decoded_gpu = hip.upload(np.full((m, k), 0x7fc1, np.uint16))
    decoder = hip.kernel(decode_probe, {'Q': '*u8', 'Y': '*bf16', 'Grid': '*u64', 'Signs': '*u8'},
                         {'K': k, 'B': 1024}, 1)
    decode_checks = []
    for arm, qq in enumerate((qg, qu)):
        decoder((m * k // 1024, 1, 1), qq, decoded_gpu, gg, ss)
        got = hip.read(decoded_gpu, (m, k), np.uint16)
        assert np.array_equal(got, wb[arm]), 'canonical BF16 decode mismatch'
        decode_checks.append(int(got.size))
    kernel = hip.kernel(fused_gu, {'G': '*u8', 'U': '*u8', 'X': '*bf16', 'Y': '*bf16', 'Grid': '*u64', 'Signs': '*u8'},
                        {'M': m, 'N': n, 'K': k, 'BM': 64, 'BN': 64, 'BK': 64}, 1)
    launch = lambda: kernel((m // 64, n // 64, 1), qg, qu, xx, yy, gg, ss)
    launch()
    got = bf16_float(hip.read(yy, (n, m), np.uint16))
    assert np.isfinite(got).all() and np.any(got != 0)
    nmse = float(np.sum((got.astype(np.float64) - reference) ** 2) / np.sum(reference.astype(np.float64) ** 2))
    assert nmse < 1e-6, nmse
    samples = []
    for _ in range(32):
        row, col = int(rng.integers(n)), int(rng.integers(m))
        gate = min(float(np.dot(x[row].astype(np.float64), w[0, col].astype(np.float64))), 10.)
        up = np.clip(np.dot(x[row].astype(np.float64), w[1, col].astype(np.float64)), -10., 10.)
        expected = float(bf16_float(bf16_bits(np.array([(gate / (1 + np.exp(-gate))) * up])))[0])
        error = abs(float(got[row, col]) - expected)
        assert error <= max(1e-6, abs(expected) * .016), (row, col, error, expected)
        samples.append(error)
    # Timing only after all numerical checks; diagnostic kernel, not complete FFN.
    for _ in range(5):
        launch()
    times = []
    for _ in range(5):
        start, end = hip.event(), hip.event()
        hip.call('hipEventRecord', start, C.c_void_p())
        for _ in range(10):
            launch()
        hip.call('hipEventRecord', end, C.c_void_p())
        hip.call('hipEventSynchronize', end)
        elapsed = C.c_float()
        hip.call('hipEventElapsedTime', C.byref(elapsed), start, end)
        times.append(elapsed.value / 10)
    after = bf16_float(hip.read(yy, (n, m), np.uint16))
    assert np.array_equal(got, after)
    for cpu, gpu in ((q[0].ravel(), qg), (q[1].ravel(), qu), (grid, gg), (signs, ss), (xb, xx)):
        assert np.array_equal(cpu, hip.read(gpu, cpu.shape, cpu.dtype)), 'input mutated'
    result = {'scope': 'single identity-routed expert GU only; synthetic operands; no production speedup claim or packed-FFN comparison',
              'triton': triton.__version__, 'runtime': '/opt/rocm/lib/libamdhip64.so',
              'shape_MNK': [m, n, k], 'decoder_bitexact_words': decode_checks,
              'full_hidden_words': int(got.size), 'full_hidden_nmse': nmse,
              'fp64_spots': len(samples), 'max_fp64_bf16_absolute_error': max(samples),
              'event_ms': times, 'median_ms': float(np.median(times)),
              'useful_TF_s': (4 * m * n * k) / (np.median(times) * 1e9),
              'immutable_inputs_pass': True, 'repeated_output_bitexact': True,
              'guard_limit': 'no suballocation redzones; full writes/shape and CPU oracles only; not integration-qualified',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'header_sha256': hashlib.sha256(header_path.read_bytes()).hexdigest()}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    hip.close()


if __name__ == '__main__':
    main()
