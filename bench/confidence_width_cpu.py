"""Causal held-out width diagnostics; conditional states, not a generation replay."""
import argparse
from pathlib import Path
import json
import re
import struct
import collections
import numpy as np

# Read only GGUF metadata and three small/range-selected tensors. No model load.
def headers(path):
    with path.open('rb') as f:
        def number(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
        def string(): return f.read(number('Q')).decode()
        formats={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        def value(kind):
            if kind in formats:return number(formats[kind])
            if kind==8:return string()
            if kind==9:
                subtype,count=number('I'),number('Q')
                if subtype in formats:f.seek(count*struct.calcsize(formats[subtype]),1)
                else:
                    for _ in range(count):value(subtype)
                return None
            raise ValueError('unsupported GGUF field')
        assert f.read(4)==b'GGUF' and number('I')==3
        tensors,fields=number('Q'),number('Q');alignment=32
        for _ in range(fields):
            key=string();v=value(number('I'))
            if key=='general.alignment':alignment=v
        found={}
        for _ in range(tensors):
            name=string();shape=[number('Q') for _ in range(number('I'))]
            found[name]=(shape,number('I'),number('Q'))
        start=(f.tell()+alignment-1)//alignment*alignment
    return {name:(shape,kind,start+offset) for name,(shape,kind,offset) in found.items()}

def bf16(raw):return (np.asarray(raw,dtype=np.uint16).astype(np.uint32)<<16).view(np.float32)

def captures(manifest,model):
    hs=headers(model)
    shape,kind,offset=hs['dflash.dspark.confidence.weight'];assert shape==[5376] and kind==30
    w=bf16(np.memmap(model,mode='r',dtype='<u2',offset=offset,shape=(5376,))).astype(np.float64)
    shape,kind,offset=hs['dflash.dspark.confidence.bias'];assert shape==[1] and kind==0
    bias=float(np.memmap(model,mode='r',dtype='<f4',offset=offset,shape=(1,))[0])
    shape,kind,offset=hs['dflash.dspark.markov.w1'];assert shape==[256,129280] and kind==30
    w1=np.memmap(model,mode='r',dtype='<u2',offset=offset,shape=(129280,256))
    result=[]
    for item in json.loads(manifest.read_text())['cases']:
        metadata=json.loads(Path(item['metadata']).read_text())
        raw=np.fromfile(Path(item['capture'])/'confidence_hidden.f32',dtype='<f4').reshape(5,5120)
        assert np.isfinite(raw).all()
        match=re.search(r'draft=\[([^]]*)\].*acc=(\d+)',item['verification_line'])
        proposals=[int(v) for v in match.group(1).split()]
        previous=[metadata['seed_token'],proposals[0]]
        logits=[float(w[:5120]@raw[i]+w[5120:]@bf16(w1[previous[i]])+bias) for i in range(2)]
        probabilities=[float(1/(1+np.exp(-v))) for v in logits]
        result.append(dict(case=item['name'],position=metadata['position'],probabilities=probabilities,
                           accepted=int(match.group(2))-1))
    return result

def threshold_diagnostic(rows,costs):
    split=len(rows)//2;train,test=rows[:split],rows[split:]
    # Only training confidence values/labels determine the fixed threshold.
    thresholds=sorted(set([0.,1.]+[r['probabilities'][1] for r in train]))
    def score(data,t):
        widths=[2 if r['probabilities'][1]<t else 3 for r in data]
        outputs=sum(1+min(r['accepted'],q-1) for r,q in zip(data,widths))
        seconds=sum(costs[q] for q in widths)
        return dict(outputs=outputs,scenario_seconds=seconds,conditional_rate=outputs/seconds,
                    widths=dict(collections.Counter(widths)))
    threshold=max(thresholds,key=lambda t:score(train,t)['conditional_rate'])
    fixed=score(test,0.);heldout=score(test,threshold)
    return dict(train_count=len(train),test_count=len(test),threshold=threshold,train=score(train,threshold),
                heldout=heldout,fixed3= fixed,conditional_gain=heldout['conditional_rate']/fixed['conditional_rate']-1)

def feedback_diagnostic(grid,saving):
    cases={c['mode']:c for c in grid['cases']}
    q2=cases['fixed2-buckets-head1']['rounds'];q3=cases['fixed3-buckets-head1']['rounds'];split=len(q3)//2
    costs={2:sum(r['seconds'] for r in q2[:len(q2)//2])/(len(q2)//2)-saving,
           3:sum(r['seconds'] for r in q3[:split])/split-saving}
    states=collections.defaultdict(list)
    for i in range(1,split):states[q3[i-1]['accepted']].append(q3[i]['accepted'])
    policy={state:max([2,3],key=lambda q:sum(1+min(a,q-1) for a in labels)/len(labels)/costs[q])
            for state,labels in states.items()}
    heldout=[(policy.get(q3[i-1]['accepted'],3),q3[i]['accepted']) for i in range(split,len(q3))]
    outputs=sum(1+min(a,q-1) for q,a in heldout);seconds=sum(costs[q] for q,a in heldout)
    fixed_outputs=sum(1+a for q,a in heldout);fixed_seconds=len(heldout)*costs[3]
    return dict(training_rounds=split,heldout_rounds=len(heldout),training_costs=costs,policy=policy,
                heldout_widths=dict(collections.Counter(q for q,a in heldout)),outputs=outputs,fixed3_outputs=fixed_outputs,
                conditional_gain=(outputs/seconds)/(fixed_outputs/fixed_seconds)-1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.root.resolve();runs=root.parent/'.cache/ds41-runs';out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():p.error('refusing reused output')
    model=root/'state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-mtp-native-v1/model.gguf'
    grid=json.loads((runs/'decode17-current-kernel-settings-grid/results.json').read_text())
    c2=next(c for c in grid['cases'] if c['mode']=='fixed2-buckets-head1');c3=next(c for c in grid['cases'] if c['mode']=='fixed3-buckets-head1')
    costs={2:c2['decode_s']/len(c2['rounds']),3:c3['decode_s']/len(c3['rounds'])}
    summary={'scope':'CPU conditional one-step heldout diagnostics, not trajectory simulation or measured TPS', 'cohorts':{},'feedback':{}}
    for name,relative in [('current32','decode17-normal-split5-draft1024-q3/captures/cases/manifest.json'),('reference64','speculation64k-reference-screen/cases/manifest.json')]:
        rows=captures(runs/relative,model);diagnostics={}
        for saving in [0.,.007]:diagnostics[str(saving)]=threshold_diagnostic(rows,{q:v-saving for q,v in costs.items()})
        summary['cohorts'][name]={'source':str(runs/relative),'rows':rows,'diagnostics':diagnostics}
    for saving in [0.,.007]:summary['feedback'][str(saving)]=feedback_diagnostic(grid,saving)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({**summary,'cohorts':{k:{'diagnostics':v['diagnostics']} for k,v in summary['cohorts'].items()}},indent=2))
if __name__=='__main__':main()
