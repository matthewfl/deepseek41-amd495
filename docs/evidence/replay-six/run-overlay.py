import os,sys,subprocess
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from amd495_defaults import EXECUTOR_DEFAULTS
own='/home/llm-server/.cache/ds41-worktrees/ffn17-replay6'
env={k:v for k,v in os.environ.items() if not k.startswith(('LUCE_','GGML_'))};env.update(EXECUTOR_DEFAULTS);env['LD_LIBRARY_PATH']=own+'/build/replay6'
a=['gdb','--return-child-result','-batch','-ex','set pagination off','-ex','run','-ex','thread apply all bt','--args',own+'/build/replay6/fixture']
r=subprocess.run(a,env=env,cwd=own);sys.exit(r.returncode)
