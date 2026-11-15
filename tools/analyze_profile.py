#!/usr/bin/env python3
"""CPU-only rocprof CSV analysis. Rows and joins spill to a temporary SQLite DB.

Durations are nanoseconds. GPU unions are wall-clock occupancy, not hardware
utilization; summed kernel time can exceed wall time. No critical path is inferred
without dependency edges. Case clocks must be verified or explicitly selected.
"""
import argparse
from functools import lru_cache
import csv
import json
import re
import sqlite3
import tempfile
import sys
import time
from pathlib import Path


def rows(path):
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'Start_Timestamp', 'End_Timestamp', 'Thread_Id', 'Correlation_Id'}
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'{path}: missing or duplicate CSV headers')
        if not required <= set(reader.fieldnames):
            raise ValueError(f'{path}: missing {required - set(reader.fieldnames)}')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'{path}: ambiguous/malformed CSV row')
            begin, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
            if end < begin:
                raise ValueError(f'{path}: negative interval')
            yield begin, end, row['Thread_Id'], row['Correlation_Id'], row.get('Kernel_Name', row.get('Function', ''))


def union_ns(intervals):
    """Input must be sorted by start; constant-memory union, including nesting."""
    total = 0
    left = right = None
    for begin, end in intervals:
        if left is None:
            left, right = begin, end
        elif begin <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = begin, end
    return total + (right - left if left is not None else 0)


@lru_cache(maxsize=4096)
def metadata(label):
    # Values such as name= may contain spaces; tensors retain dtype and dimensions.
    return dict(re.findall(r'(\w+)=(.*?)(?= \w+=|$)', label))


@lru_cache(maxsize=4096)
def shape_label(label):
    return ' '.join(f'{k}={v}' for k,v in metadata(label).items()
                    if k in ('op','out','fusion','mode') or re.fullmatch(r'src\d+',k))


def category(kernel, marker):
    op = metadata(marker).get('op')
    if op:
        return 'ggml.' + op
    for pattern, name in [('fillBuffer', 'runtime.fill'), ('copyBuffer', 'runtime.copy'),
                          ('flash_attn', 'kernel.attention'), ('mul_mat', 'kernel.matmul'),
                          ('dequant', 'kernel.dequantize'), ('rms_norm', 'kernel.rms_norm')]:
        if pattern.lower() in kernel.lower():
            return name
    return 'unclassified'


# Ordered source-name evidence, deliberately independent of the dispatch-start op.
# A dispatch can fuse several nodes, so the GGML op is not a family fallback.
FAMILY_RULES = [
    ('moe_ffn', 'DS41 grouped compact/native expert projection', r'(?:mmb_(?:iq2_selector_)?routed_(?:glu_)?kernel|ds41_bulk_native_(?:project|gate_up))'),
    ('moe_ffn', 'ds41 IQ1 route GEMV', r'ds41_iq1::route_gemv'),
    ('moe_ffn', 'explicit MoE/expert kernel', r'(?:_moe|\bmoe|expert)'),
    ('attention', 'flash/indexed attention kernel', r'(?:flash_attn|ds4_?indexed_?attn|ds4_prefill_two_pass::)'),
    ('hc', 'HC kernel namespace/prefix', r'(?:hc_boundary|(?:^|::|[ <])hc_)'),
    ('copy_fill', 'copy/fill kernel', r'(?:copybuffer|fillbuffer|concat_outer1_uint4|(?:^|::|[ <])(?:copy|cpy|fill)[_<])'),
    ('quantization', 'quantize/dequantize kernel', r'(?:dequant|quantize)'),
    ('routing_indexing', 'softmax/router/topk/indexer kernel', r'(?:softmax|router|top_?k|indexer)'),
    ('other_linear', 'other matrix/GEMM/BLAS kernel', r'(?:mul_mat|gemm|hipblas)'),
    ('elementwise', 'explicit elementwise/norm/rope kernel', r'(?:rms_norm|layer_norm|rope|silu|gelu|(?:^|::)(?:add|mul|scale|clamp|repeat|sum|tanh|sigmoid)[_<])'),
]


@lru_cache(maxsize=4096)
def kernel_family(name):
    for family, rule, pattern in FAMILY_RULES:
        if re.search(pattern, name, re.IGNORECASE):
            return family, rule
    return 'unknown', 'no source-name rule matched'


def choose_clock(cases, extent):
    """Reject unsupported/ambiguous clock inference; containment is evidence only."""
    candidates = {}
    for clock in ('monotonic_ns', 'monotonic_raw_ns'):
        spans = [(c['begin'][clock], c['end'][clock]) for c in cases]
        candidates[clock] = bool(spans) and all(extent[0] <= a < b <= extent[1] for a, b in spans)
    matches = [k for k, v in candidates.items() if v]
    return {'selected': matches[0] if len(matches) == 1 else None,
            'case_containment': candidates, 'method': 'whole-case containment in SDK trace extent',
            'status': 'verified_by_exclusion' if len(matches) == 1 else 'ambiguous_or_no_match'}


def load(db, kind, path):
    db.execute(f'CREATE TABLE {kind}(a INTEGER,b INTEGER,tid TEXT,cid TEXT,name TEXT)')
    db.executemany(f'INSERT INTO {kind} VALUES(?,?,?,?,?)', rows(path))
    db.execute(f'CREATE INDEX {kind}_time ON {kind}(a,b)')
    db.execute(f'CREATE INDEX {kind}_cid ON {kind}(cid)')
    db.execute(f'CREATE INDEX {kind}_thread ON {kind}(tid,a,b)')
    db.commit()


def index_dispatch(db):
    """Outward integer bins prune candidates; original ns decide containment.

    Coarse coordinates avoid SQLite RTree float precision at large timestamps.
    An adaptive bin width keeps every relative coordinate within signed int32.
    CROSS JOIN in lookup forces the spatial index before exact scope filtering.
    """
    db.execute("CREATE TABLE dispatch AS SELECT * FROM marker WHERE name LIKE 'ggml.dispatch%'")
    origin, end = db.execute('SELECT MIN(a),MAX(b) FROM dispatch').fetchone()
    origin = origin or 0
    width = max(1_000_000, ((end or origin)-origin)//(2**30)+1)
    db.execute('CREATE VIRTUAL TABLE dispatch_interval USING rtree_i32(id,lo,hi)')
    db.execute('INSERT INTO dispatch_interval SELECT rowid,(a-?)/?,(b-?+?-1)/? FROM dispatch',
               (origin,width,origin,width,width))
    return origin,width


def innermost_dispatch(db, api, coordinates):
    origin,width = coordinates
    # floor(start), ceil(end) preserve every truly containing interval.
    lower = (api[0]-origin)//width
    upper = -((origin-api[1])//width)
    # Events outside the index's coordinate range cannot match a dispatch.
    if upper < 0 or lower > 2**31-1:
        return None
    return db.execute("SELECT d.name FROM dispatch_interval r CROSS JOIN dispatch d ON d.rowid=r.id "
                      "WHERE r.lo<=? AND r.hi>=? AND d.tid=? AND d.a<=? AND d.b>=? "
                      "ORDER BY d.b-d.a,d.a DESC LIMIT 1",
                      (lower,upper,api[2],api[0],api[1])).fetchone()


def summarize(db, table, where='1', params=(), quantiles=True):
    count, duration = db.execute(f'SELECT COUNT(*),COALESCE(SUM(b-a),0) FROM {table} WHERE {where}', params).fetchone()
    busy = union_ns(db.execute(f'SELECT a,b FROM {table} WHERE {where} ORDER BY a', params))
    quantile_values = {}
    for name, fraction in ([('p50', .5), ('p90', .9), ('p99', .99)] if quantiles else []):
        quantile_values[name] = db.execute(f'SELECT b-a FROM {table} WHERE {where} ORDER BY b-a LIMIT 1 OFFSET ?', (*params, max(0, int((count-1)*fraction)))).fetchone()[0] if count else None
    return {'count': count, 'summed_ns': duration, 'union_wall_ns': busy, 'duration_quantiles_ns': quantile_values}


def probe_clock(probes):
    matches = [name for name,key in [('monotonic_ns','monotonic'),('monotonic_raw_ns','raw')]
               if probes and all(p['status']==0 and p['before'][key] <= p['sdk_timestamp'] <= p['after'][key] for p in probes)]
    return matches[0] if len(matches)==1 else None


def analyze(directory, prefix='server', clock=None, top=30, clock_probe=None, log=None):
    log = log or (lambda message: None)
    directory = Path(directory)
    with tempfile.TemporaryDirectory(prefix='ds41-profile-') as temp:
        db = sqlite3.connect(str(Path(temp) / 'trace.sqlite'))
        db.execute('PRAGMA temp_store=FILE')
        for kind, suffix in [('kernel', 'kernel'), ('api', 'hip_api'), ('marker', 'marker_api')]:
            log(f'loading {kind} CSV and indexes')
            load(db, kind, directory / f'{prefix}_{suffix}_trace.csv')
            log(f'loaded {kind}: {db.execute("SELECT COUNT(*) FROM " + kind).fetchone()[0]} rows')
        log('building spatial dispatch interval index')
        coordinates = index_dispatch(db)
        db.execute('CREATE TABLE joined(a INTEGER,b INTEGER,name TEXT,category TEXT,label TEXT,api TEXT,latency INTEGER,join_status TEXT,family TEXT,family_rule TEXT)')
        # Duplicate correlation IDs are explicitly rejected, never multiplied by joins.
        db.execute('CREATE TABLE unique_api AS SELECT cid,MIN(a) a,MAX(b) b,tid,name,COUNT(*) n FROM api GROUP BY cid')
        db.execute('CREATE INDEX unique_api_cid ON unique_api(cid)')
        log('joining kernels to APIs and dispatch ranges')
        for number,(a,b,tid,cid,name) in enumerate(db.execute('SELECT * FROM kernel'),1):
            if number % 100000 == 0:
                log(f'joined {number} kernels')
            api = db.execute('SELECT a,b,tid,name,n FROM unique_api WHERE cid=?', (cid,)).fetchone()
            label = ''
            status = 'missing_api'
            if api and api[4] == 1:
                status = 'no_dispatch_marker'
                scope = innermost_dispatch(db, api, coordinates)
                if scope:
                    label = scope[0]
                    status = 'joined'
            elif api:
                status = 'ambiguous_api_correlation'
            db.execute('INSERT INTO joined VALUES(?,?,?,?,?,?,?,?,?,?)', (a,b,name,category(name,label),shape_label(label),api[3] if api and api[4]==1 else '',a-api[0] if api and api[4]==1 else None,status,*kernel_family(name)))
        db.commit()
        extent = db.execute('SELECT MIN(a),MAX(b) FROM (SELECT a,b FROM kernel UNION ALL SELECT a,b FROM api UNION ALL SELECT a,b FROM marker)').fetchone()
        progress_path = directory / 'progress.json'
        cases = json.loads(progress_path.read_text()).get('cases', []) if progress_path.exists() else []
        evidence = choose_clock(cases, extent)
        if clock_probe:
            probes = json.loads(Path(clock_probe).read_text())
            selected = probe_clock(probes)
            evidence.update(selected=selected,status='verified_by_sdk_bracketing' if selected else 'ambiguous_probe',probe_path=str(clock_probe),probe_samples=probes)
        if clock:
            evidence.update(selected=clock, status='explicit_override')
        bounds = [('all', extent[0],extent[1])]
        if evidence['selected']:
            bounds += [(c['name'],c['begin'][evidence['selected']],c['end'][evidence['selected']]) for c in cases]
        phase_windows = []
        request_summaries = {}
        if evidence['selected']:
            for c in cases:
                lo, hi = c['begin'][evidence['selected']], c['end'][evidence['selected']]
                request_path = directory / (c['name'] + '.json')
                request = json.loads(request_path.read_text()) if request_path.exists() else {}
                request_summaries[c['name']] = {k:request[k] for k in ('actual_prompt_tokens','prefilled_tokens','cached_prefix_tokens','committed_output_tokens','prefill_s','decode_s') if k in request}
                rounds = db.execute("SELECT MIN(a),MAX(b),COUNT(*),SUM(b-a) FROM marker WHERE a>=? AND b<=? AND name LIKE 'ds4.spec_decode.round %'",(lo,hi)).fetchone()
                first_round,last_round,count,round_sum = rounds
                if first_round is None:
                    continue
                for phase,a,b in [('prefill',lo,first_round),('decode_rounds',first_round,last_round)]:
                    name = c['name'] + '_' + phase + '_envelope'
                    bounds.append((name,a,b))
                    phase_windows.append({'name':name,'cpu_begin_ns':a,'cpu_end_ns':b,'round_count':count,'summed_round_ns':round_sum,'note':'Marker-based phase envelope; GPU kernels clipped at CPU phase boundary. Prefill includes final single-token paged step before first speculative round.'})
                if c['name'] == 'cold64k' and request.get('actual_prompt_tokens') == 65536:
                    late = db.execute("SELECT a,b,name FROM marker WHERE a>=? AND b<=? AND name LIKE 'ds4.layer_range %' AND name LIKE '% mode=dense %' AND name LIKE '% tokens=1023 %' AND name LIKE '% layer_begin=0 %' ORDER BY a DESC LIMIT 1",(lo,first_round)).fetchone()
                    if late:
                        name = 'cold64k_late_prefill_64512_to65536_envelope'
                        bounds.append((name,late[0],first_round))
                        phase_windows.append({'name':name,'cpu_begin_ns':late[0],'cpu_end_ns':first_round,'initial_marker':late[2],'tokens_from':64512,'tokens_to':65536,'note':'Final 1023-token bulk chunk, including truncated late-layer cones, followed by held-back single-token paged step. Explicit boundaries require 65536-token request and 3072-token chunk provenance.'})
        result = {'kernel_family_rules': [{'family':family,'rule':rule,'regex':pattern} for family,rule,pattern in FAMILY_RULES], 'kernel_family_policy':'First matching source kernel-name rule wins, independent of GGML dispatch op. Unknown is explicit; families are name-based attribution, not measured model components.', 'request_summaries':request_summaries, 'phase_windows':phase_windows,'clock': evidence,'trace_extent_ns':extent,'cases':{},'limitations':[
            'No dependency critical path: union occupancy and summed durations are separate.',
            'Case boundary intervals are clipped; events may contribute to adjacent cases.',
            'GGML op identifies the dispatch start node; fusion=start is not proof of an independent node.',
            'Kernel families use ordered source-name rules; generic GEMM cannot prove an expert/attention role.',
            'Kernel categories without markers use explicit name patterns; all others are unclassified.',
            'CPU unions across threads are wall occupancy, not CPU core time; sums include nested scopes.',
            'Exact quantiles use SQLite sorting on disk; raw CSV rows are streamed.']}
        for case, left, right in bounds:
            log(f'summarizing case {case}')
            db.execute('DROP TABLE IF EXISTS selected')
            db.execute('CREATE TEMP TABLE selected AS SELECT MAX(a,?) a,MIN(b,?) b,name,category,label,api,latency,join_status,family,family_rule FROM joined WHERE a<? AND b>?',(left,right,right,left))
            db.execute('CREATE INDEX selected_kernel ON selected(name,a)')
            db.execute('CREATE INDEX selected_family ON selected(family,a)')
            db.execute('CREATE INDEX selected_category ON selected(category,a)')
            entry = {'wall_ns':right-left,'gpu':summarize(db,'selected'),'categories':{},'cpu':{}}
            for (cat,) in db.execute('SELECT DISTINCT category FROM selected'):
                entry['categories'][cat] = summarize(db,'selected','category=?',(cat,))
            entry['kernel_families'] = {}
            for (family,) in db.execute('SELECT DISTINCT family FROM selected'):
                stats = summarize(db,'selected','family=?',(family,))
                stats['rule_counts'] = dict(db.execute('SELECT family_rule,COUNT(*) FROM selected WHERE family=? GROUP BY family_rule',(family,)))
                entry['kernel_families'][family] = stats
            entry['kernel_stats'] = []
            for name,family in db.execute('SELECT DISTINCT name,family FROM selected ORDER BY name'):
                stats = summarize(db,'selected','name=?',(name,))
                stats.update(kernel=name,kernel_family=family)
                entry['kernel_stats'].append(stats)
            entry['launch_to_kernel_definition'] = 'kernel_start minus correlated HIP API start; includes host API duration and queue delay'
            entry['join_counts'] = dict(db.execute('SELECT join_status,COUNT(*) FROM selected GROUP BY join_status'))
            entry['top_kernel_op_shapes'] = [dict(zip(('kernel','dispatch_metadata','count','summed_ns','launch_to_kernel_ns_mean'),(n,metadata(label),count,duration,latency))) for n,label,count,duration,latency in db.execute('SELECT name,label,COUNT(*),SUM(b-a),AVG(latency) FROM selected GROUP BY name,label ORDER BY SUM(b-a) DESC LIMIT ?',(top,))]
            for table in ('api','marker'):
                db.execute('DROP TABLE IF EXISTS cpu_selected')
                db.execute(f'CREATE TEMP TABLE cpu_selected AS SELECT MAX(a,?) a,MIN(b,?) b,tid,name FROM {table} WHERE a<? AND b>?',(left,right,right,left))
                db.execute('CREATE INDEX cpu_thread_time ON cpu_selected(tid,a)')
                db.execute('CREATE INDEX cpu_time ON cpu_selected(a)')
                entry['cpu'][table] = summarize(db,'cpu_selected',quantiles=False)
                db.execute('DROP TABLE IF EXISTS cpu_operations')
                db.execute("CREATE TEMP TABLE cpu_operations AS SELECT a,b,substr(name,1,instr(name || ' ',' ')-1) operation FROM cpu_selected")
                db.execute('CREATE INDEX cpu_operation_time ON cpu_operations(operation,a)')
                entry['cpu'][table]['operations'] = {}
                for (operation,) in db.execute('SELECT DISTINCT operation FROM cpu_operations'):
                    entry['cpu'][table]['operations'][operation] = summarize(db,'cpu_operations','operation=?',(operation,),quantiles=False)
                entry['cpu'][table]['top_ranges'] = [dict(zip(('name','count','summed_ns'), row)) for row in db.execute('SELECT name,COUNT(*),SUM(b-a) FROM cpu_selected GROUP BY name ORDER BY SUM(b-a) DESC LIMIT ?',(top,))]
                entry['cpu'][table]['per_thread_union_ns'] = {tid:union_ns(db.execute('SELECT a,b FROM cpu_selected WHERE tid=? ORDER BY a',(tid,))) for (tid,) in db.execute('SELECT DISTINCT tid FROM cpu_selected')}
                if table == 'marker':
                    entry['cpu']['marker_classes'] = {}
                    for kind,condition in [('dispatch',"name LIKE 'ggml.dispatch%'"),('read',"name LIKE '%read%'"),('wait',"name LIKE '%wait%'"),('background',"name LIKE 'ds4.quant.%' OR name LIKE 'ds4.expert.%' OR name LIKE '%background%'")]:
                        entry['cpu']['marker_classes'][kind] = summarize(db,'cpu_selected',condition,quantiles=False)
            result['cases'][case] = entry
        log('analysis complete')
        db.close()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--prefix', default='server')
    parser.add_argument('--clock', choices=['monotonic_ns','monotonic_raw_ns'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--clock-probe', type=Path, help='JSON timestamp bracketing samples from the same SDK')
    parser.add_argument('--top', type=int, default=30)
    args = parser.parse_args()
    started = time.monotonic()
    def log(message):
        print(f'[profile +{time.monotonic()-started:.1f}s] {message}',file=sys.stderr,flush=True)
    args.output.write_text(json.dumps(analyze(args.directory,args.prefix,args.clock,args.top,args.clock_probe,log),indent=2)+'\n')


if __name__ == '__main__':
    main()
