#!/usr/bin/env python3
"""Summarize frozen selector-control windows and read-only raw telemetry."""
import argparse,json,re,statistics,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('artifact',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
pat=re.compile(r'WINDOW phase(timing|warmup) arm(\d) window(-?\d+) queries(\d+) launches(\d+) elapsed_ms([\d.]+) mean_ms([\d.]+)')
out={'scope':'whole hidden-only GU GPU-event means; telemetry host-window association with 1s firmware filter, not causal attribution','cases':{}}
for q in (128,341):
 d=a.artifact/f'q{q}'; marks=[json.loads(x) for x in (d/'stdout-marks.jsonl').read_text().splitlines()]; samples=[json.loads(x) for x in (d/'metrics.jsonl').read_text().splitlines()]; wins=[]
 for mark in marks:
  m=pat.search(mark['line'])
  if not m or m[1]!='timing':continue
  arm,w,queries,n=map(int,m.group(2,3,4,5)); elapsed,mean=map(float,m.group(6,7)); end=mark['mono_ns']; start=end-int(elapsed*1e6)
  # Marks occur after event synchronization; only approximate host association.
  selected=[bytes.fromhex(s['raw_hex']) for s in samples if start<=(s['mono_begin_ns']+s['mono_end_ns'])//2<=end]
  wins.append({'arm':arm,'window':w,'launches':n,'elapsed_ms':elapsed,'mean_ms':mean,'telemetry_samples':len(selected),'gfxclk_raw_mean':statistics.mean(struct.unpack_from('<H',b,174)[0] for b in selected) if selected else None})
 assert len(wins)==8 and [w['arm'] for w in wins]==[0,1,1,0]*2
 med=[statistics.median(w['mean_ms'] for w in wins if w['arm']==arm) for arm in (0,1)]
 rounds=[]
 for i in (0,4):
  values=[statistics.mean(w['mean_ms'] for w in wins[i:i+4] if w['arm']==arm) for arm in (0,1)]
  rounds.append({'baseline_ms':values[0],'candidate_ms':values[1],'speedup':values[0]/values[1]})
 out['cases'][q]={'windows':wins,'median_baseline_ms':med[0],'median_candidate_ms':med[1],'speedup':med[0]/med[1],'paired_rounds':rounds,'round2_over_round1':{str(arm):rounds[1]['baseline_ms' if arm==0 else 'candidate_ms']/rounds[0]['baseline_ms' if arm==0 else 'candidate_ms'] for arm in (0,1)}}
s=json.dumps(out,indent=2)+'\n';print(s,end='')
if a.output:a.output.write_text(s)
