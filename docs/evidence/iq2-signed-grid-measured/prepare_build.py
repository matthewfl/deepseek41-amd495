from pathlib import Path
import json,shlex,subprocess,hashlib
main=Path('/home/llm-server/ds41-adaptive-runtime');private=Path('/home/llm-server/ds41-iq2-signed-grid');build=main/'build/server';out=Path(__file__).parent
entry=next(c for c in json.loads((build/'compile_commands.json').read_text()) if c['file'].endswith('/mmb.cu'))
cmd=shlex.split(entry['command']);source=Path(entry['file']);oldobj=cmd[cmd.index('-o')+1];cmd[cmd.index('-o')+1]=str(out/'mmb-signed-grid.o');cmd[cmd.index(str(source))]=str(private/source.relative_to(main));cmd+=['-DDS41_MMB_IQ2_SIGNED_GRID','-I'+str(private/source.parent.relative_to(main))]
for f in ['IQ2_PREFETCH','PAIRED_BM128','PAIRED_K16_LOOP','PAIRED_SHORT_A','Q2_PREFETCH']:assert '-DDS41_MMB_'+f in cmd
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'],text=True).strip().splitlines()[-1]
assert line.startswith(': && ') and line.endswith(' && :');link=shlex.split(line[5:-5]);link[link.index(oldobj)]=str(out/'mmb-signed-grid.o');link[link.index('-o')+1]=str(out/'variant/lib/ggml-hip/libggml-hip.so.0.9.11')
plan={'cwd':str(build),'compile':cmd,'link':link,'macro':'DS41_MMB_IQ2_SIGNED_GRID','expected_active_geometry':'IQ2 GU128x128/32x64','expected_lds':55296,'baseline_lds':55296,'hard_limits':{'lds':65536,'architectural_vgpr':256},'spills':'report and measure if valid, no automatic veto','runtime':'await parent release; frozen paired libraries required','source_hash':hashlib.sha256((private/source.relative_to(main)).read_bytes()).hexdigest()}
(out/'build-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(shlex.join(cmd))
