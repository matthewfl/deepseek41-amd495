"""Single CPU-only ablation; creates no production header or policy change."""
import json,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'bench'))
from confidence_controller_replay import run
captures=Path.home()/'.cache/ds41-runs/decode17-q3-seed-block2-confidence-capture-v1'
with tempfile.TemporaryDirectory() as temporary:
    work=Path(temporary);(work/'common').mkdir()
    source=(root/'runtime/src/common/adaptive_spec_width.h').read_text()
    old='if (best_width >= 2 && steps_ > 0 && steps_ % kProbeInterval == 0) {'
    assert source.count(old)==1
    (work/'common/adaptive_spec_width.h').write_text(source.replace(old,'if (false && best_width >= 2 && steps_ > 0 && steps_ % kProbeInterval == 0) {'))
    for name,include in [('current',root/'runtime/src'),('disabled',work)]:
        subprocess.run(['c++','-std=c++17','-O0','-I'+str(include),str(root/'bench/confidence_controller_replay.cpp'),'-o',str(work/name)],check=True)
    for phase,cost in [('cold',[106.194336,130.578552]),('continued',[110.806870,132.753677])]:
        rows=json.loads((captures/(phase+'-confidence-conservative.json')).read_text())['rows']
        current=run(work/'current',rows,cost);disabled=run(work/'disabled',rows,cost)
        for begin in ([0,25] if phase=='cold' else [0]):
            for name,decisions in [('current',current),('disabled',disabled)]:
                selected=decisions[begin:];outputs=sum(x['outputs']for x in selected);milliseconds=sum(x['cost_ms']for x in selected)
                print(phase,begin,name,'outputs',outputs,'scenario_ms',milliseconds,'conditional_rate',outputs*1000/milliseconds)
        print('changed',[(i,rows[i]['accepted'],a['q'],b['q'])for i,(a,b)in enumerate(zip(current,disabled))if a['q']!=b['q']])
