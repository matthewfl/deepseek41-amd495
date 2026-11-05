#!/usr/bin/env python3
"""Actual compact GU TAIL=true/false exact full-tile diagnostic only."""
import argparse,pathlib,subprocess,json,fcntl,shutil,hashlib,ast
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
subprocess.run(['python',str(root/'bench/prepare_iq2_gu_ablation.py'),'--build',str(a.build),'--output',str(out)],check=True)
s=(out/'gu-ablation.cu').read_text();h=(root/'bench/iq2_gu_ablation.inc').read_text().replace('template<int MODE>','template<int MODE,bool FULL=false>').replace('32,64,WT,true,true>','32,64,WT,!FULL,true>')
assert 'WT,!FULL,true>' in h
h=h.replace('resources((const void*)diagnostic_gu<1>,1)','resources((const void*)diagnostic_gu<0,true>,1)')
h=h.replace('if(mode==1)diagnostic_gu<1>','if(mode==1)diagnostic_gu<0,true>')
lo=h.index(' // Full ordinary GU on repeated canonical');h=h[:lo]+'''launch(1);CK(hipDeviceSynchronize());equal_output(preload.p,out.p,"TAILfalse_vs_TRUE_full_roster");
'''
# Reuse identical sustained host-only timing, four150ms windows per kernel.
tree=ast.parse((root/'bench/prepare_gu_k16_delivery.py').read_text());t=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(q,ast.Name) and q.id=='new' for q in n.targets) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))
t=t.replace('(order^(round&1))+3','(order^(round&1))').replace('mode-3','mode').replace('mode:{3,4}','mode:{0,1}')
h+=t+'''return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\\n",e.what());return 1;}
'''
inc=out/'fulltile.inc';inc.write_text(h);s=s[:s.rindex('#include "')]+f'#include "{inc}"\n';(out/'gu-ablation.cu').write_text(s);plan=json.loads((out/'plan.json').read_text());plan['source_sha256']=hashlib.sha256(s.encode()).hexdigest();plan['scope']='actual fullIQ2GU TAILtrue versusfalse, full128route roster only';(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.compile:print('SOURCE READY');raise SystemExit
cmd=plan['compile']+['-UNDEBUG']
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=a.build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:subprocess.run(cmd,cwd=a.build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(plan['link'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print('COMPILE ONLY terminal')
