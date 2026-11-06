#!/usr/bin/env python3
"""Partition completed prepare wall spans; projections are inside attention graph."""
import argparse,json,re
from pathlib import Path
from analyze_cohort_wall_timing import analyze as analyze_wall

FIELDS=[('hc_pre_attn_ms','HC attention prelude'),
 ('attention_graph_build_ms','Attention graph construction/allocation'),
 ('attention_graph_compute_ms','Attention graph execution: projections, indexer, KV and attention'),
 ('attention_read_ms','Attention readback'),('hc_post_attn_ms','HC attention postlude'),
 ('hc_pre_ffn_ms','HC FFN prelude'),('engine_unclassified_ms','Other engine preparation')]
NESTED=['nested_hc_pre_build_ms','nested_hc_pre_input_ms','nested_hc_pre_compute_ms',
 'diagnostic_engram_read_ms','diagnostic_engram_wait_ms','diagnostic_engram_apply_ms']
def analyze(log,http_wall_s,allow_nonempty_partial=False):
    wall=analyze_wall(log,http_wall_s)
    records=[]
    for line in log.splitlines():
        if line.startswith('[ds41-cohort-wall]'):
            records.append({'wall':dict(re.findall(r'(\w+)=([^ ]+)',line)),'groups':[]})
        elif line.startswith('[ds41-cohort-prepare]'):
            assert records,'Prepare record precedes cohort wall record'
            records[-1]['groups'].append(dict(re.findall(r'(\w+)=([^ ]+)',line)))
    assert records
    for record in records:
        w=record['wall'];groups=record['groups']
        assert len(groups)==3 and [g['kind']for g in groups]==['normal','kv_only','no_completed_graph']
        assert sum(int(g['calls'])for g in groups)==int(w['calls_prepare'])
        assert all(g['status']==w['status']for g in groups)
        assert all(g['clock']=='steady_cpu_wall'and g['gpu_busy']=='unmeasured'for g in groups)
        for g in groups:
            assert g['engine_accounting_valid']=='1'
            assert int(g['full_calls'])+int(g['clipped_calls'])<=int(g['calls'])
            assert int(g['failed_calls'])<=int(g['calls'])
            assert abs(sum(float(g[k])for k,_ in FIELDS)-float(g['engine_total_ms']))<=.01
        assert abs(sum(float(g['outer_ms'])for g in groups)-float(w['prepare_ms']))<=1+int(w['calls_prepare'])*.5
        if w['status']!='complete'and not allow_nonempty_partial:
            assert int(w['calls_prepare'])==0,'Nonempty partial cohort: do not merge with complete request'
    selected=[r for r in records if r['wall']['status']=='complete'];assert len(selected)==1
    selected=selected[0];w=selected['wall'];assert w['members']=='4','Require selected four-member cohort'
    groups=selected['groups'];prepare_s=float(w['prepare_ms'])/1000
    assert prepare_s>0
    rows=[]
    def row(name,seconds):
        return {'phase':name,'seconds':seconds,'prepare_fraction':seconds/prepare_s,'http_wall_fraction':seconds/http_wall_s}
    for field,label in FIELDS:rows.append(row(label,sum(float(g[field])for g in groups)/1000))
    engine_s=sum(float(g['engine_total_ms'])for g in groups)/1000
    stager_s=prepare_s-engine_s
    assert stager_s>=-.00002,'Engine total exceeds prepare scope'
    rows.append(row('Stager preparation outside engine counters',stager_s))
    assert abs(sum(r['seconds']for r in rows)-prepare_s)<=.00002
    nested=[row(field,sum(float(g[field])for g in groups)/1000)for field in NESTED]
    return {'scope':'Owner-thread wall spans at existing synchronous boundaries; no isolated kernel service/busy measurement',
      'http_wall_s':http_wall_s,'prepare_s':prepare_s,'engine_s':engine_s,'partition':rows,
      'nested_diagnostics_not_additive':nested,'selected_groups':groups,'complete_report':w,
      'other_records':[r for r in records if r is not selected],
      'macro_wall_partition':wall,
      'limitations':['Attention graph execution includes Q/KV/output projections, indexer selection and conversions, not only attention.',
        'HC prelude parent spans already contain nested build/input/compute; never sum diagnostics into the partition.',
        'Engram diagnostic counters may overlap or have incomplete device-path coverage; not additive.',
        'Outer group and macro prepare timer boundaries differ slightly; partition uses macro prepare minus engine total.',
        'Engine other includes unattributed transport/setup; zero diagnostics do not prove zero work.',
        'Full/clipped counts do not provide separate per-shape timing.',
        'Do not rescale older traced kernel-family seconds onto this untraced wall run.']}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--log',type=Path,required=True);p.add_argument('--http-wall-seconds',type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert a.http_wall_seconds>0
    result=analyze(a.log.read_text(errors='replace'),a.http_wall_seconds);result['source_log']=str(a.log);a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
if __name__=='__main__':main()
