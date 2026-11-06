#!/usr/bin/env python3
"""Prepare one current-source private decoder candidate; never executes it."""
import pathlib,json,hashlib,shlex,difflib
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');out=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1';out.mkdir(exist_ok=True,parents=True)
src=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';s=src.read_text()
anchor='__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet(uint32_t packet, unsigned exponent) {'
scalar=''
fast='''
    if (exponent>=2 && exponent<=252) {
        const uint32_t base=exponent<<7;
        const uint32_t t0=(base-128)<<16;
        const uint32_t t1=base|((base|64)<<16);
        const uint32_t t2=(base+128)|(((base+128)|64)<<16);
        const uint32_t t3=(base+256)|(((base+256)|64)<<16);
        uint32_t pairs[4];
#pragma unroll
        for(int j=0;j<4;++j) {
            const unsigned p=(packet>>(8*j))&255;
            const uint32_t sel=((p&3)*0x202u)|((p&0x30)*0x202000u)|0x01000100u;
            const uint32_t low=__builtin_amdgcn_perm(t1,t0,sel);
            const uint32_t high=__builtin_amdgcn_perm(t3,t2,sel);
            const uint32_t mask=(p&4?0x0000ffffu:0u)|(p&64?0xffff0000u:0u);
            const uint32_t signs=((p&8)<<12)|((p&128)<<24);
            pairs[j]=((low&~mask)|(high&mask))^signs;
        }
        return make_uint4(pairs[0],pairs[1],pairs[2],pairs[3]);
    }
'''
v=s.replace(anchor,scalar+anchor+fast);assert v!=s
start=v.index('                const float scale = __uint_as_float',v.index('template <int BM>\n__device__ __forceinline__ void mmb_load_native_fp4_tile'))
end=v.index('                result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);',start)+len('                result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);')
v=v[:start]+'                result = mmb_decode_native_fp4_packet(packet, exponent);'+v[end:]
f=out/'mmb-native-packed-bf16.cu';f.write_text(v);(out/'baseline.cu').write_text(s);(out/'source.diff').write_text(''.join(difflib.unified_diff(s.splitlines(True),v.splitlines(True))))
e=next(x for x in json.load(open(root/'build/server/compile_commands.json')) if x['file'].endswith('/mmb.cu'));cmd=shlex.split(e['command']);cmd[cmd.index(e['file'])]=str(f);cmd[cmd.index('-o')+1]=str(out/'candidate.o');cmd+=['-I'+str(src.parent)]
plan={'compile':cmd,'cwd':e['directory'],'source':str(src),'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'candidate_sha256':hashlib.sha256(v.encode()).hexdigest(),'scope':'private packet normal exponent arm and guarded direct packet decoder reuse only; existing canonical fallback and raw prefetch retained','production_modified':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out)
