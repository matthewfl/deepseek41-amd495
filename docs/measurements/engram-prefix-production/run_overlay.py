#!/usr/bin/env python3
"""Random target only; caller must hold the shared GPU/build lock."""
import os,sys,subprocess,pathlib
root=pathlib.Path(os.environ.get('DS41_NATIVE_ROOT','/home/llm-server/ds41-adaptive-runtime'))
sys.path.insert(0,str(root/'tools'))
from amd495_defaults import EXECUTOR_DEFAULTS
own=str(pathlib.Path(__file__).resolve().parents[3])
env={k:v for k,v in os.environ.items() if not k.startswith(('LUCE_','GGML_'))};env.update(EXECUTOR_DEFAULTS);env['DS41_ENGRAM_PREFIX_TEST']='1';env['LD_LIBRARY_PATH']=own+'/build/prefix'
a=['gdb','--return-child-result','-batch','-ex','set pagination off','-ex','run','-ex','thread apply all bt','--args',own+'/build/prefix/fixture']
r=subprocess.run(a,env=env,cwd=own);sys.exit(r.returncode)
