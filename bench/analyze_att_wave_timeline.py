#!/usr/bin/env python3
"""Audit decoded ATT wave timelines offline; never infer global GPU utilization.

States follow rocprofiler-sdk 7.14.1 trace_decoder_types.h. Input is one
UI output directory, with already-qualified complete waves. Output is JSON.
"""
import argparse, collections, hashlib, json, pathlib
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('ui', type=pathlib.Path)
args=ap.parse_args()
for root in [args.ui.resolve()]:
 events=collections.defaultdict(collections.Counter);total=collections.Counter();slots=collections.defaultdict(list); identities=set(); hashes={}
 for f in root.glob('se*wv*.json'):
  hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
  w=json.loads(f.read_text())['wave'];identities.add((w['cu'],w['simd']));t=w['begin'];slots[w['slot']].append((t,w['end']))
  for state,duration in w['timeline']:
   assert state in range(5) and duration>=0
   events[t][state]+=1;events[t+duration][state]-=1;total[state]+=duration;t+=duration
  assert t==w['end']
 assert len(identities)==1 and hashes, identities
 for spans in slots.values():
  spans.sort();assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
 active=collections.Counter();result=collections.Counter();prev=min(events);peak=0
 for t,changes in sorted(events.items()):
  dt=t-prev;n=sum(active.values());peak=max(peak,n)
  if n:
   result['resident_ticks']+=dt
   if active[2]:result['any_EXEC_ticks']+=dt
   else:
    result['no_EXEC_ticks']+=dt
    if active[3]==n:result['all_WAIT_ticks']+=dt
    if active[4]==n:result['all_STALL_ticks']+=dt
    if active[3]+active[4]==n:result['all_WAIT_or_STALL_ticks']+=dt
  else:result['no_sampled_wave_ticks']+=dt
  active.update(changes);assert all(v>=0 for v in active.values());prev=t
 assert not any(active.values())
 occ=json.loads((root/'occupancy.json').read_text());fields=occ['occupancy_fields'];idx=fields.index('is_ext');ext=collections.Counter(row[idx] for key,rows in occ.items() if key.isdecimal() for row in rows)
 out={'input_sha256':hashes,'sampled_cu_simd':sorted(identities),'source':str(root),'wave_count':sum(map(len,slots.values())),'timeline_closure_pass':True,'slot_overlap_check_pass':True,'sampled_wave_peak':peak,'wave_state_ticks':dict(total),'union_ticks':dict(result),'union_fraction':{k:v/result['resident_ticks'] for k,v in result.items() if k!='no_sampled_wave_ticks'},'occupancy_extended_records':dict(ext),'scope':'sampled SIMD only; EXEC is a decoder state, not an instruction-issue utilization counter; captures are not matched thermal/output timing controls'}
 print(json.dumps(out,indent=2))
