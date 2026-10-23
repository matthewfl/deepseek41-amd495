#!/usr/bin/env python3
"""Summarize bounded near-tie qualification records and reached mismatch audits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROW = re.compile(r'\[ds4-spec-near-row\] step=(\d+) pos=(\d+) row=(\d+) proposal=(\d+) top1=(\d+) rank=(\d+) gap=(\S+) ratio=(\S+) kept=([01])')

def analyze(directory):
    result_file = directory/'results.json'
    log_file = directory/'gdb.log'
    record = json.loads(result_file.read_text())
    if not record['passed'] or record.get('gdb_exit') != 0:
        raise ValueError(f'{directory}: qualification did not exit cleanly')
    owner = record['final_metrics']['backend'].get('owner', {})
    frozen = record.get('freeze_experts', False)
    if frozen and (owner.get('published') != 0 or owner.get('compact_published') != 0):
        raise ValueError(f'{directory}: expert publication occurred in frozen trial')
    lines = log_file.read_text(errors='replace').splitlines()
    cursor = 0
    requests = []
    for request in record['requests']:
        end = next(i for i in range(cursor, len(lines))
                   if '[server] chat DONE '+request['response_id']+' ' in lines[i])
        rows = []
        for line in lines[cursor:end]:
            m = ROW.search(line)
            if not m: continue
            rows.append(dict(zip(('step','position','row','proposal','target_top1','rank','logit_gap','probability_ratio','kept'),
                [int(m[i]) for i in range(1,7)]+[float(m[7]),float(m[8]),bool(int(m[9]))])))
        cursor = end+1
        histogram = Counter()
        for row in rows:
            rank = row['rank']
            histogram['2' if rank==2 else '3-5' if rank<=5 else '6-10' if rank<=10 else '11-100' if rank<=100 else '>100'] += 1
        requests.append({**{k:request[k] for k in ('label','actual_prompt_tokens','committed_output_tokens',
            'cached_prefix_tokens','prefilled_tokens','post_prefill_decode_tokens_per_s',
            'speculation_accept_rate','decode_s','prefill_s')},
            'reached_mismatches':len(rows), 'mismatch_rank_buckets':dict(histogram),
            'mismatches_with_probability_ratio_at_least':{
                str(r):sum(row['probability_ratio']>=r for row in rows) for r in (.99,.95,.9,.8,.5)},
            'kept_mismatch_decisions':sum(row['kept'] for row in rows),
            'mismatch_rows':rows})
    return {'run_directory':str(directory.resolve()),'minimum_probability_ratio':record['minimum_probability_ratio'],
            'acceptance_audit':record['acceptance_audit'], 'freeze_experts':frozen,
            'final_expert_published':owner.get('published'), 'final_compact_expert_published':owner.get('compact_published'),
            'git_head':record['git_head'],
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (result_file,log_file)},
            'requests':requests,
            'limits':'Only reached prefix rows are counted. Cross-threshold counts are not TPS forecasts: future histories diverge. Full-logit head and audit costs are included.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps({'runs':[analyze(run) for run in args.runs]},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
