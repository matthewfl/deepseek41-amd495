#!/usr/bin/env python3
"""Clock-boundary and multi-thread attribution regression; no perf/GPU work."""
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('analysis',Path(__file__).resolve().parents[2]/'tools/analyze_spec_cpu_perf.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
record={'native_pid':17,'cases':[{'name':'cold64k','begin':{'monotonic_ns':1_000_000_000},'end':{'monotonic_ns':4_000_000_000}}]}
log='[ds4-spec-summary] request=2 start_pos=65536 steps=4 generated=7 proposed=8 accepted=3 begin_monotonic_ns=2000000000 end_monotonic_ns=3000000000'
text='''server worker 17/18 1.999999999: 10101010 cpu-clock:u: aa prefill+0x2 (/lib/a.so)
        bb rocprofiler::worker+0x1 (/lib/librocprofiler-sdk.so)

server worker 17/19 2.000000000: 10101010 cpu-clock:u: cc verify+0x3 (/lib/a.so)
        cc verify+0x3 (/lib/a.so)
        dd owner+0x1 (/lib/b.so)

server worker 17/18 2.500000001: 10101010 cpu-clock:u: ee verify+0x4 (/lib/a.so)
        ff other+0x1 (/lib/b.so)

server worker 17/19 3.000000000: 10101010 cpu-clock:u: cc excluded (/lib/a.so)

other 31/31 2.500000001: 10101010 cpu-clock:u: cc excluded (/lib/a.so)
'''
r=a.analyze(record,log,text.splitlines(True));p={v['label']:v for v in r['phases']}
assert r['total_samples']==5 and r['outside_envelopes']==1 and r['other_pids']==1
assert p['cold64k_before_native_spec']['samples']==1
assert p['cold64k_before_native_spec']['stack_visibility_categories'][0]['name']=='SDK-visible stack'
assert p['cold64k_before_native_spec']['thread_details'][0]['comm'][0]['name']=='server worker'
v=p['cold64k_native_spec'];assert v['samples']==2 and v['sample_period_ns_sum']==20202020
assert v['top_leaf'][0]['name']=='verify (/lib/a.so)' and v['top_leaf'][0]['samples']==2
assert len(v['threads'])==2 and v['top_inclusive_frames'][0]['samples']==2
assert a.ns('9007199.254740993')==9007199254740993
print('CPU sample exact-clock/multi-thread/half-open-envelope analysis PASS')
