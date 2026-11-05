#!/usr/bin/env python3
"""Prepare canonical native FP4 eight-consecutive-value packet loader control."""
import argparse,json,pathlib,shlex,hashlib
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
e=next(x for x in json.load(open(a.build/'compile_commands.json'))if x['file'].endswith('/mmb.cu'));f=pathlib.Path(e['file']);s=f.read_text();start=s.index('template <int BM>\n__device__ __forceinline__ void mmb_load_native_fp4_tile(');end=s.index('\ntemplate <int BM, int BN',start)
new='''template <int BM>
__device__ __forceinline__ void mmb_load_native_fp4_tile(
        const uint8_t *weights, const uint8_t *scales, int rows, int ks,
        int K, uint16_t *tile) {
    constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int row = threadIdx.x / 8; row < BM; row += blockDim.x / 8) {
        const int column = (threadIdx.x % 8) * 8;
        uint4 result = make_uint4(0, 0, 0, 0);
        if (row < rows) {
            const int k = ks * MMB_BK + column;
            const uint32_t packet = *reinterpret_cast<const uint32_t *>(weights + size_t(row) * (K / 2) + k / 2);
            const unsigned exponent = scales[size_t(row) * (K / 32) + k / 32];
            const float scale = __uint_as_float(exponent == 255 ? 0x7fc00000u : exponent ? exponent << 23 : 0x00400000u);
            uint32_t pairs[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned a = (packet >> (8*j)) & 15, b = (packet >> (8*j+4)) & 15;
                const float x = scale * ((a & 8) ? -levels[a & 7] : levels[a & 7]);
                const float y = scale * ((b & 8) ? -levels[b & 7] : levels[b & 7]);
                pairs[j] = uint32_t(q4x_f2bf(x)) | (uint32_t(q4x_f2bf(y)) << 16);
            }
            result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        }
        *reinterpret_cast<uint4 *>(tile + row * MMB_LDS_STRIDE + column) = result;
    }
}
'''
v=s[:start]+new+s[end:];out=o/'mmb-native-packet.cu';out.write_text(v);cmd=shlex.split(e['command']);cmd[cmd.index(str(f))]=str(out);cmd[cmd.index('-o')+1]=str(o/'mmb-native-packet.o');cmd+=['-I'+str(f.parent)];(o/'source-plan.json').write_text(json.dumps({'compile':cmd,'cwd':e['directory'],'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'candidate_sha256':hashlib.sha256(v.encode()).hexdigest(),'scope':'original levels table retained; onlycanonicalpacket mapping/loads/LDSstore changed; geometry/arithmetic unchanged'},indent=2)+'\n')
