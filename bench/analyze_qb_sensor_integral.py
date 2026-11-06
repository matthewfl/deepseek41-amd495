#!/usr/bin/env python3
import pathlib,json,re,statistics,sys
p=pathlib.Path(sys.argv[1]);log=(p/'gdb.log').read_text();ss=[json.loads(x) for x in (p/'metrics.jsonl').read_text().splitlines()];assert json.loads((p/'run-receipt.json').read_text())['returncode']==0 and 'exited normally' in log
pulse='PULSE_BEGIN' in log
if pulse:
 assert 'PASS sensor_pulse_integral' in log and 'CPU_mod64_exact1' in log
 a=int(re.search(r'PULSE_BEGIN mono_ns(\d+)',log)[1]);z=int(re.search(r'PULSE_IDLE_AFTER_END mono_ns(\d+)',log)[1]);known=int(re.search(r'PULSE_END .* logical_bytes(\d+)',log)[1]);count=1
else:
 assert 'PASS QB_sensor_integral' in log
 a=int(re.search(r'QB_INTEGRAL_BEGIN mono_ns(\d+)',log)[1]);z=int(re.search(r'QB_IDLE_AFTER_END mono_ns(\d+)',log)[1]);calls=re.findall(r'QB_INTEGRAL_CALL index(\d+) begin_ns(\d+) end_ns(\d+) gpu_ms([\d.e+]+) wall_ms([\d.e+]+)',log);assert len(calls)==8;count=8;known=None
# Two independent quiet windows. Integrate complete response through six-second tail.
pre=[s['dram_reads_u16'] for s in ss if a-3000000000<=s['mono_begin_ns']<=a-50000000];post=[s['dram_reads_u16'] for s in ss if z-2000000000<=s['mono_begin_ns']<=z];assert len(pre)>=30 and len(post)>=30
points=[((s['mono_begin_ns']+s['mono_end_ns'])/2,s['dram_reads_u16']) for s in ss];points.sort();inside=[(t,y) for t,y in points if a<=t<=z];before=max(x for x in points if x[0]<=a);after=min(x for x in points if x[0]>=z)
def interp(t):
 for (x,y),(u,v) in zip(points,points[1:]):
  if x<=t<=u:return y+(v-y)*(t-x)/(u-x)
 raise AssertionError('no endpoint coverage')
points_in=[(a,interp(a))]+inside+[(z,interp(z))];area=sum((u-x)/1e9*(y+v)/2 for (x,y),(u,v) in zip(points_in,points_in[1:]));duration=(z-a)/1e9;pre_med=statistics.median(pre);post_med=statistics.median(post);baseline=(pre_med+post_med)/2;net_MB=area-baseline*duration
# Conservative observed quiet-window extrema bound background. Endpoint timing bound one largest sample interval * peak.
bg_low=min(pre+post);bg_high=max(pre+post);gap=max(u-x for (x,y),(u,v) in zip(points_in,points_in[1:]))/1e9;peak=max(y for t,y in points_in);edge_MB=gap*peak;lo_MB=area-bg_high*duration-edge_MB;hi_MB=area-bg_low*duration+edge_MB
mad=statistics.median(abs(x-pre_med) for x in pre);recovered=abs(post_med-pre_med)<=max(100,3*mad,.25*pre_med);below=peak<60000
sensitivity={}
for stride in [2,4]:
 coarse=points_in[::stride]
 if coarse[-1]!=points_in[-1]:coarse.append(points_in[-1])
 coarsearea=sum((u-x)/1e9*(y+v)/2 for (x,y),(u,v) in zip(coarse,coarse[1:]));sensitivity[stride]={'trapezoid_MB':coarsearea,'difference_from_full_MB':coarsearea-area}
r={'sample_resolution_sensitivity':sensitivity,'uncertainty_caveat':'Observed quiet-window extrema and one-sample endpoint edge allowance are sensitivity bounds, not rigorous bounds on unseen background drift, intersample excursions or filter nonlinearity. No unwrap.','scope':'Integral of firmware filtered rawread assuming documented decimal MB/sec, background bounded by quiet-window extrema; not exact productionDDR bytes','kind':'known_stream_pulse' if pulse else 'spaced_BF16_QB_10call_packets','pre_background':{'n':len(pre),'median':pre_med,'min':min(pre),'max':max(pre),'MAD':mad},'post_background':{'n':len(post),'median':post_med,'min':min(post),'max':max(post)},'recovery_gate':'median delta <= max(100MB/s,3preMAD,25%preMedian)','baseline_recovered':recovered,'max_rawread_in_integral':peak,'raw_below60000':below,'integral_seconds':duration,'raw_trapezoid_MB':area,'background_midpoint_MBps':baseline,'max_sample_gap_seconds':gap,'edge_uncertainty_MB':edge_MB,'net_MB':net_MB,'net_MB_bounds_observed_background_and_edge':[lo_MB,hi_MB],'known_bytes':known,'invocations':count,'firmware_read_bytes_per_invocation':net_MB*1e6/count,'per_invocation_bounds':[lo_MB*1e6/count,hi_MB*1e6/count]}
if pulse:r.update(ratio=net_MB*1e6/known,ratio_bounds=[lo_MB*1e6/known,hi_MB*1e6/known]);r['gate_pass']=below and recovered and .9<=r['ratio']<=1.1 and .9<=r['ratio_bounds'][0] and r['ratio_bounds'][1]<=1.1
else:r['gate_pass']=below and recovered;r['QB_packet_event_ms']=[float(c[3]) for c in calls];r['QB_GEMM_event_ms']=[float(c[3])/10 for c in calls];r['GEMMs']=80;r['firmware_read_bytes_per_GEMM']=r['firmware_read_bytes_per_invocation']/10;r['per_GEMM_bounds']=[x/10 for x in r['per_invocation_bounds']];r['positive_observed_lower_bound']=lo_MB>0;r['resolution_sensitivity_fraction_of_net']=max(abs(v['difference_from_full_MB'])for v in sensitivity.values())/abs(net_MB)if net_MB else None;r['sensitivity_gate']=lo_MB>0 and gap<=.075 and net_MB>0 and r['resolution_sensitivity_fraction_of_net']<=.10;r['gate_pass']=r['gate_pass']and r['sensitivity_gate']
(p/'integral-analysis.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));sys.exit(0 if r['gate_pass'] else 2)
