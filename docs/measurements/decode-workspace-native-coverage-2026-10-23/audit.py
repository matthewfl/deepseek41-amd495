"""CPU-only route coverage bounds; no capacity-policy or model changes."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/llm-server/.cache/ds41-runs/decode17-normal-direct-q3-routes')
NATIVE=3*5120*2304*17//32
COMPACT=5120*2304*(66+66+84)//256

def collect(paths):
    count=Counter();weight=Counter();native_count=0;native_weight=0;total=0;total_weight=0
    for path in paths:
        layers=json.load(open(path));assert len(layers)==40 and {x['layer']for x in layers}==set(range(40))
        for layer in layers:
            assert layer['q']==3 and len(layer['routes'])==3
            for row in layer['routes']:
                assert len(row)==6
                for route in row:
                    assert 0<=route['id']<384 and route['format']in(4,16)
                    w=abs(route['weight'])
                    if not w:continue
                    key=(layer['layer'],route['id']);count[key]+=1;weight[key]+=w;total+=1;total_weight+=w
                    if route['format']==4:native_count+=1;native_weight+=w
    return {'count':count,'weight':weight,'total':total,'total_weight':total_weight,'native_count':native_count,'native_weight':native_weight}

def ranking(stats,metric,n):
    return set(sorted(stats[metric],key=lambda k:(-stats[metric][k],k))[:n])
def cover(stats,keys):
    routes=sum(stats['count'][k]for k in keys);weight=sum(stats['weight'][k]for k in keys)
    return {'active_route_slots':routes,'route_fraction':routes/stats['total'],'absolute_route_weight_fraction':weight/stats['total_weight']}

def main():
    manifest=json.load(open(ROOT/'ffn-route-capture-manifest.json'))
    paths=[Path(x['directory'])/'routes.json'for x in manifest];assert len(paths)==8
    all_stats=collect(paths);train=collect(paths[:4]);test=collect(paths[4:])
    result={'scope':'8 untimed q3 target-verification windows, all40layers; includes tentative/rejected verifier lanes. Not committed-token-only or a representative independent workload.',
      'native_expert_payload_bytes':NATIVE,'compact_expert_payload_bytes':COMPACT,'native_minus_compact_per_route_bytes':NATIVE-COMPACT,
      'windows':len(paths),'total_route_slots':all_stats['total'],'unique_layer_experts':len(all_stats['count']),
      'observed_native_route_fraction':all_stats['native_count']/all_stats['total'],
      'observed_native_weight_fraction':all_stats['native_weight']/all_stats['total_weight'],
      'top_n':[],'per_layer':[],'provenance_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths}}
    for n in [72,80,128,256,500,580]:
        row={'resident_experts':n,'native_payload_bytes':n*NATIVE,'in_sample_count_rank':cover(all_stats,ranking(all_stats,'count',n)),
             'in_sample_weight_rank':cover(all_stats,ranking(all_stats,'weight',n)),
             'first4_count_rank_last4_coverage':cover(test,ranking(train,'count',n))}
        row['in_sample_count_rank']['layers_represented']=len({k[0]for k in ranking(all_stats,'count',n)})
        result['top_n'].append(row)
    for layer in range(40):
        keys={k for k in all_stats['count']if k[0]==layer};c=Counter({k:all_stats['count'][k]for k in keys});w=Counter({k:all_stats['weight'][k]for k in keys});stats={'count':c,'weight':w,'total':sum(c.values()),'total_weight':sum(w.values())}
        result['per_layer'].append({'layer':layer,'unique_experts':len(keys),'slots':stats['total'],'top2_route_fraction':cover(stats,ranking(stats,'count',2))['route_fraction'],'top12_route_fraction':cover(stats,ranking(stats,'count',12))['route_fraction']})
    (Path(__file__).with_name('summary.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('total/unique/nativefraction',result['total_route_slots'],result['unique_layer_experts'],result['observed_native_route_fraction'])
    for r in result['top_n']:print(r)

if __name__=='__main__':main()
