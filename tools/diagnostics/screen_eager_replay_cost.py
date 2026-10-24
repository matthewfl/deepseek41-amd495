"""Build one isolated diagnostic TU, run <=60s, summarize actual replay phases.
Run this entire script under the shared GPU flock. Existing native build is read-only.
"""
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess

root=Path(os.environ.get('DS41_NATIVE_ROOT','/home/llm-server/ds41-adaptive-runtime'))
own=Path(__file__).resolve().parents[2];build=root/'build/server';out=own/'build/replay-cost';out.mkdir(parents=True,exist_ok=True)
command=next(x['command'] for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('check_eager_replay.cu'))
args=shlex.split(command);args[args.index('-o')+1]=str(out/'fixture.o');args[-1]=str(own/'tests/runtime/screen_eager_replay_cost.cu')
with (out/'build.log').open('w') as log:
    subprocess.run(args,cwd=build,stdout=log,stderr=subprocess.STDOUT,check=True)
    line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-eager-replay'],text=True).splitlines()[-1]
    args=shlex.split(line)[2:-2];args[args.index('CMakeFiles/ds41-gpu-eager-replay.dir/tests/runtime/check_eager_replay.cu.o')]=str(out/'fixture.o');args[args.index('-o')+1]=str(out/'fixture')
    subprocess.run(args,cwd=build,stdout=log,stderr=subprocess.STDOUT,check=True)
with (out/'run.jsonl').open('w') as log,(out/'run.stderr').open('w') as err:
    subprocess.run([str(out/'fixture')],stdout=log,stderr=err,check=True,timeout=60)
rows=[json.loads(line) for line in (out/'run.jsonl').read_text().splitlines()];summary={}
for mode in dict.fromkeys(row['mode'] for row in rows):
    group=[row for row in rows if row['mode']==mode]
    summary[mode]={field:statistics.median(row[field] for row in group) for field in ('scope_ms','submit_ms','wall_ms','event_span_ms')}
    summary[mode].update(samples=len(group),**{field:sum(row[field] for row in group) for field in ('warmups','captures','replays','evictions')})
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
