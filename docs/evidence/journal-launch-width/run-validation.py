import os,sys,subprocess,pathlib
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from amd495_defaults import EXECUTOR_DEFAULTS
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');own=pathlib.Path('/home/llm-server/.cache/ds41-worktrees/ffn17-journal');env={k:v for k,v in os.environ.items()if not k.startswith(('LUCE_','GGML_','DS41_'))};env.update(EXECUTOR_DEFAULTS);env['LD_LIBRARY_PATH']=str(own/'build/replay6')
for label,key in [('prefix','DS41_ENGRAM_PREFIX_TEST'),('target64k','DS41_PAGED_TARGET_64K')]:
 case=env.copy();case[key]='1'
 with (own/'build/replay6'/f'{label}-gdb.log').open('w')as log:
  run=subprocess.run(['gdb','--return-child-result','-batch','-ex','run','-ex','thread apply all bt','--args',str(root/'build/server/ds41-gpu-paged-mtp-target')],env=case,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 print(label,run.returncode,flush=True)
 if run.returncode:sys.exit(run.returncode)
