#!/usr/bin/env python3
"""Prepare one private native decode source; no compile/GPU invocation."""
import pathlib,argparse,json,hashlib,shlex
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
e=next(c for c in json.load(open(a.build/'compile_commands.json'))if c['file'].endswith('/mmb.cu'));src=pathlib.Path(e['file']);s=src.read_text();old='                value = scale * ((code & 8) ? -levels[code & 7] : levels[code & 7]);'
new='''                const unsigned mag = code & 7;
                const uint32_t magnitude_bits = mag >= 2 ? ((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22) : mag ? 0x3f000000u : 0u;
                const float magnitude = __uint_as_float(magnitude_bits);
                value = scale * ((code & 8) ? -magnitude : magnitude);'''
assert s.count(old)==1;assert s.count('    constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};')==1
v=s.replace(old,new).replace('    constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};','    // Exact native E2M1 magnitude bits; sign/scale arithmetic unchanged.')
f=out/'mmb-native-e2m1-bits.cu';f.write_text(v);cmd=shlex.split(e['command']);cmd[cmd.index(str(src))]=str(f);cmd[cmd.index('-o')+1]=str(out/'mmb-native-e2m1-bits.o');cmd+=['-I'+str(src.parent)]
r={'scope':'one private native magnitude lookup replacement; no geometry/prefetch/precision changes','source_sha256':hashlib.sha256(s.encode()).hexdigest(),'variant_sha256':hashlib.sha256(v.encode()).hexdigest(),'compile':cmd,'cwd':e['directory'],'gates':['CPU16codes×256scales exact F32/BF16 inclsignedzero/NaN/overflow','Compiled native BIG/SMALL GU/down resources, zero scratch and no dependent levels VMEM; no assumed occupancy','Full hidden/final bitwise operator oracle and matched wholeFFN timing before integration']};(out/'source-plan.json').write_text(json.dumps(r,indent=2)+'\n');print(f)
