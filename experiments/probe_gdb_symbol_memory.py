from pathlib import Path
import subprocess,os,json
import argparse
parser=argparse.ArgumentParser(description='Measure debugger symbols before main, without model/device initialization')
parser.add_argument('--binary',required=True)
parser.add_argument('--library-path',default=os.environ.get('LD_LIBRARY_PATH',''))
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'records/gdb-memory-before-main')
args=parser.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=True)
binary=args.binary
env=os.environ.copy()
env['LD_LIBRARY_PATH']=args.library_path
code="import os,json,pathlib; p=pathlib.Path('/proc/%d/status'%os.getpid()); s={l.split(':')[0]:int(l.split()[1]) for l in p.read_text().splitlines() if l.startswith(('VmRSS:','RssAnon:','RssFile:','VmSwap:'))}; print('GDB_MEMORY_JSON='+json.dumps(s))"
for mode in ['on','off']:
 args=['gdb','-q','--batch','-iex','set debuginfod enabled off','-iex','set auto-solib-add '+mode,'-ex','set confirm off','-ex','set disable-randomization off','-ex','break main','-ex','run','-ex','python '+code,'-ex','kill','--args',binary,'--help']
 result=subprocess.run(args,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
 (root/(mode+'.log')).write_text(result.stdout)
 for line in result.stdout.splitlines():
  if line.startswith('GDB_MEMORY_JSON='):print(mode,line)
 (root/(mode+'-command.json')).write_text(json.dumps(args,indent=2)+'\n')
