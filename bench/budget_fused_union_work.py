#!/usr/bin/env python3
"""Actual fixed-pair WMMA/source-payload budget, not physical traffic or wall cap."""
import argparse,array,pathlib,statistics,math,json,hashlib
p=argparse.ArgumentParser();p.add_argument('selections',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out={'scope':'actual64K fixed disjointpairs;sourcepayload/issuedarithmetic notDDR;proportionalscalingnotrigorousspeedupbound','cases':{}}
for name in ['stream-3-source-2-frontier-65536','stream-2-source-14-frontier-65536']:
 raw=(a.selections/(name+'.i32')).read_bytes();assert len(raw)==1048576;v=array.array('i');v.frombytes(raw);u=[len(set(v[t*512:(t+1)*512])|set(v[(t+1)*512:(t+2)*512]))+129 for t in range(0,512,2)];st=[math.ceil(x/16)for x in u];n=statistics.mean(st);amp=n/40
 out['cases'][name]={'payload_sha256':hashlib.sha256(raw).hexdigest(),'U_mean':statistics.mean(u),'U_min':min(u),'U_max':max(u),'U16_mean':n*16,'stages_mean':n,'arithmetic_amplification':amp,'baseline_WMMA_per_pair':20480,'fused_WMMA_mean_per_pair':n*512,'fused_issued_GFLOP_512queries':sum(st)*512*8192/1e9,'baseline_issued_GFLOP_512queries':256*20480*8192/1e9,'baseline_KV_source_bytes_per_pair':2*2*640*512*2,'fused_KV_source_bytes_mean_per_pair':n*2*16*512*2,'fused_F32partial_LDS_write_plus3reads_bytes_mean_per_pair':n*2*(16384+49152)}
a.output.write_text(json.dumps(out,indent=2)+'\n')
