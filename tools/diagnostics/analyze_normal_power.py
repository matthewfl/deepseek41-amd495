import json,re,pathlib,statistics,hashlib,sys
p=pathlib.Path(sys.argv[1]); a=[json.loads(s) for s in (p/'power-metrics.jsonl').read_text().splitlines()];results=json.loads((p/'results.json').read_text());log=(p/'gdb.log').read_text();bounds={int(n):(int(b),int(e)) for n,b,e in re.findall(r'\[ds4-spec-summary\] request=(\d+).*?begin_monotonic_ns=(\d+) end_monotonic_ns=(\d+)',log)}
start=bounds[2][0]-int(results['requests'][1]['prefill_s']*1e9)
windows={'cold_prefill_inferred':(start,bounds[2][0]),'cold_prefill_interior':(start+2_000_000_000,bounds[2][0]-2_000_000_000),'cold_decode_exact':bounds[2],'continued_decode_exact':bounds[3]}
s={'source':str(p),'sources_sha256':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ['results.json','gdb.log','power-metrics.jsonl']},'sample_count':len(a),'windows':{}}
for name,(b,e) in windows.items():
 x=[z for z in a if b<=z['monotonic_ns']<=e];r={'begin_monotonic_ns':b,'end_monotonic_ns':e,'samples':len(x)}
 for key in ['socket_mw','gfx_mw','core_mw','gfx_mhz','gfx_limit_mhz','temperature_gfx_centi','busy_percent']:
  v=[z[key] for z in x];r[key]={'min':min(v),'median':statistics.median(v),'mean':statistics.mean(v),'max':max(v)}
 r['counter_delta_first_to_last_samples']={k:(x[-1]['throttle'][k]-x[0]['throttle'][k])%2**32 for k in x[0]['throttle']};r['counter_interval_seconds']=(x[-1]['monotonic_ns']-x[0]['monotonic_ns'])/1e9;s['windows'][name]=r
s['whole_capture_delta']={k:(a[-1]['throttle'][k]-a[0]['throttle'][k])%2**32 for k in a[0]['throttle']}
print(json.dumps(s,indent=2))
