#!/usr/bin/env python3
"""Equal eight-expert comparison with the frozen production GU code object."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from check_triton_iq2_gu import Hip, make_fixture, bf16_float
from compile_triton_iq2_gu import grouped_gu, decode_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    m, n, k, experts = 2304, 128, 5120, 8
    rng = np.random.default_rng(912)
    fixtures = []
    for e in range(experts):
        fixture = make_fixture(m, n, k, 721 + e)
        # Retain decoded BF16 oracle, but discard the duplicate F32 plane.
        fixtures.append((fixture[2], fixture[3], fixture[5], fixture[7]))
        grid, signs = fixture[:2]
        del fixture
    q = np.stack([f[0] for f in fixtures], axis=1)
    xb = np.concatenate([f[2] for f in fixtures])
    ids = np.concatenate([e * n + rng.permutation(n) for e in range(experts)]).astype(np.int32)
    expected = np.concatenate([f[3][ids[e*n:(e+1)*n] - e*n] for e, f in enumerate(fixtures)])
    wb = np.stack([f[1] for f in fixtures], axis=1)
    del fixtures
    hip = Hip()
    guards = []

    def upload(array):
        array = np.ascontiguousarray(array)
        payload = array.view(np.uint8).ravel()
        owner = np.full(payload.size + 512, 0xa7, np.uint8)
        owner[256:-256] = payload
        base = hip.upload(owner)
        pointer = C.c_void_p(base.value + 256)
        guards.append((base, pointer, owner, array.shape, array.dtype))
        return pointer

    qg, qu = upload(q[0]), upload(q[1])
    gg, ss, xx, ii = upload(grid), upload(signs), upload(xb), upload(ids)
    shape = (experts*n, m)
    yy = [upload(np.full(shape, 0x7fc1, np.uint16)) for _ in range(2)]
    bounds = upload(np.arange(experts+1, dtype=np.int32) * n)
    dst = upload(np.arange(experts*n, dtype=np.int32))
    desc = upload(np.arange(experts, dtype=np.uint32))
    formats = upload(np.full(experts, 16, np.uint8))
    decoder = hip.kernel(decode_probe, {'Q': '*u8', 'Y': '*bf16', 'Grid': '*u64', 'Signs': '*u8'}, {'K': k, 'B': 1024}, 1)
    decoded_out = upload(np.full((experts*m, k), 0x7fc1, np.uint16))
    for arm, pointer in enumerate((qg, qu)):
        decoder((experts*m*k//1024, 1, 1), pointer, decoded_out, gg, ss)
        got = hip.read(decoded_out, (experts, m, k), np.uint16)
        assert np.array_equal(got, wb[arm]), 'full canonical decoder mismatch'
    del wb, got

    candidate = hip.kernel(grouped_gu,
        {'G': '*u8', 'U': '*u8', 'X': '*bf16', 'Y': '*bf16', 'Grid': '*u64', 'Signs': '*u8', 'Ids': '*i32'},
        {'M': m, 'N': n, 'K': k, 'BM': 64, 'BN': 64, 'BK': 64}, 1)
    assembly = candidate.assembly
    assert int(re.search(r'amdhsa_private_segment_fixed_size (\d+)', assembly)[1]) == 0
    assert int(re.search(r'\.vgpr_spill_count:\s*(\d+)', assembly)[1]) == 0
    (args.output / 'candidate.amdgcn').write_text(assembly)
    module_path = Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out'
    production_sha = hashlib.sha256(module_path.read_bytes()).hexdigest()
    assert production_sha == 'c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420'
    module, kernel = C.c_void_p(), C.c_void_p()
    hip.call('hipModuleLoad', C.byref(module), str(module_path).encode())
    hip.modules.append(module)
    symbol = '_ZN12_GLOBAL__N_134mmb_iq2_selector_routed_glu_kernelILi128ELi128ELi32ELi64ELi48ELb1EEEvPKhS2_PKPKvS6_mPKtPfPtbPKiSC_SC_PKjiifS2_'
    hip.call('hipModuleGetFunction', C.byref(kernel), module, symbol.encode())
    (args.output/'loaded-maps.txt').write_text('\n'.join(
        line for line in Path('/proc/self/maps').read_text().splitlines()
        if any(key in line for key in ['libamdhip', 'libhsa-runtime', 'rocprofiler', 'aqlprofile']))+'\n')
    values = [qg, qu, C.c_void_p(), C.c_void_p(), C.c_size_t(m*k//256*66), xx,
              C.c_void_p(), yy[0], C.c_bool(False), ii, dst, bounds, desc,
              C.c_int(m), C.c_int(k), C.c_float(10.), formats]
    params = (C.c_void_p * len(values))(*[C.cast(C.byref(v), C.c_void_p) for v in values])

    def production():
        hip.call('hipModuleLaunchKernel', kernel, m//128, experts, 1, 256, 1, 1, 0,
                 C.c_void_p(), params, C.c_void_p())

    def triton():
        candidate((m//64, n//64, experts), qg, qu, xx, yy[1], gg, ss, ii)

    launches = [production, triton]

    def validate():
        outputs = []
        for arm, launch in enumerate(launches):
            poison = np.full(shape, 0x7fc1, np.uint16)
            hip.call('hipMemcpy', yy[arm], C.c_void_p(poison.ctypes.data), C.c_size_t(poison.nbytes), 1)
            launch()
            result = bf16_float(hip.read(yy[arm], shape, np.uint16))
            assert np.isfinite(result).all() and np.any(result != 0)
            nmse = float(np.sum((result.astype(np.float64)-expected)**2)/np.sum(expected.astype(np.float64)**2))
            assert nmse < 1e-6, (arm, nmse)
            outputs.append((result, nmse))
        return outputs

    before = validate()
    # Both owners and all source inputs remain resident throughout both arms.
    for _ in range(30):
        production()
        triton()
    hip.call('hipDeviceSynchronize')
    windows = []
    for arm in [0, 1, 1, 0, 1, 0, 0, 1]:
        start, end = hip.event(), hip.event()
        hip.call('hipEventRecord', start, C.c_void_p())
        for _ in range(160):
            launches[arm]()
        hip.call('hipEventRecord', end, C.c_void_p())
        hip.call('hipEventSynchronize', end)
        elapsed = C.c_float()
        hip.call('hipEventElapsedTime', C.byref(elapsed), start, end)
        windows.append({'arm': arm, 'calls': 160, 'total_ms': elapsed.value, 'per_call_ms': elapsed.value/160})
    after = validate()
    for old, new in zip(before, after):
        assert np.array_equal(old[0], new[0]), 'unstable repeated result'
    mutable = {p.value for p in [*yy, decoded_out]}
    for base, pointer, owner, _, _ in guards:
        got = hip.read(base, owner.shape, np.uint8)
        assert np.array_equal(got[:256], owner[:256]) and np.array_equal(got[-256:], owner[-256:]), 'redzone damaged'
        if pointer.value not in mutable:
            assert np.array_equal(got, owner), 'immutable source changed'
    medians = [float(np.median([w['per_call_ms'] for w in windows if w['arm'] == arm])) for arm in range(2)]
    result = {'scope': 'equal eight-expert complete GU with BF16 gather reads and hidden edge; synthetic operands, equal128 counts; excludes routing construction, mixed formats, down and full FFN; no server claim',
              'production_sha256': production_sha, 'candidate_sha256': candidate.module_sha256,
              'candidate_metadata': candidate.metadata, 'shape_experts_M_N_K': [experts,m,n,k],
              'decoder_bitexact_words': 2*experts*m*k, 'hidden_words_per_arm': int(np.prod(shape)),
              'before_nmse': [x[1] for x in before], 'after_nmse': [x[1] for x in after],
              'guards_and_immutable_sources_pass': True, 'repeated_outputs_bitexact_pass': True,
              'windows': windows, 'median_ms_production_triton': medians,
              'production_over_triton': medians[0]/medians[1],
              'useful_TF_s_production_triton': [4*experts*m*n*k/(t*1e9) for t in medians],
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'result.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
    print(json.dumps(result, indent=2, default=str), flush=True)
    hip.close()


if __name__ == '__main__':
    main()
