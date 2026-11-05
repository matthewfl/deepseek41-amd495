#!/usr/bin/env python3
"""Bounded selected-phase role audit; input already filtered from saved CSV."""
import argparse,json,pathlib
p=argparse.ArgumentParser();p.add_argument('selected',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();phases=json.loads(a.selected.read_text());out=[]
for s in phases:
    rows=sorted(s['rows'],key=lambda r:int(r['Dispatch_Id']));oa=0;kv=0;hc=0;gu=0;ro=0
    for i,r in enumerate(rows):
        name=r['Kernel_Name']
        if 'Cijk_' not in name:continue
        x=int(r['Grid_Size_X']);y=int(r['Grid_Size_Y']);N=2048;role='unresolved';M=K=None;edge='BF16 operands/output; F32acc' if '_BBS_' in name else 'source-checked below'
        if 'packed_compute' in s['label']:
            if x==384:role='router_member'+str(ro);ro+=1;M,K=384,5120
            elif x==2304:role='shared_gate_or_up_'+str(gu);gu+=1;M,K,N=2304,5120,8192
            elif x==5120:role='shared_down';M,K,N=5120,2304,8192
        else:
            if '_SB_' in name:role='HC_attn' if hc==0 else 'HC_ffn';hc+=1;M,K=24,20480;edge='F32 weights/input/output; F32 scalarFMA'
            elif '_BSS_' in name:
                role='indexer_query';M,K=4096,1280;edge='BF16 operands/F32output/F32acc; scalar nonWMMA'
                nxt=next(z for z in rows[i+1:] if 'rope_norm' in z['Kernel_Name']);N=int(nxt['Grid_Size_X'])//32
            elif x==512:role=['attention_KV','compressor_KV','compressor_gate'][kv];kv+=1;M,K=512,5120
            elif x==1280:role='Q_A';M,K=1280,5120
            elif x==32768:role='Q_B';M,K=32768,1280
            elif x==25600:role='Engram_KV';M,K=25600,6144
            elif x==1024:role='output_A_group'+str(oa);oa+=1;M,K=1024,4096
            elif x==5120:role='output_B';M,K=5120,8192
            elif x==128:
                before=rows[i-1];z=int(before['Grid_Size_X'])
                if z==65536:role='indexer_key';M,K,N=128,512,1024
                else:role='indexer_scalar_projection';M,K,N=32,5120,1023 if y==8 else 2048
        seconds=(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e9
        is_bf16='_BBS_' in name
        ideal=(2*M*K+2*K*N+2*M*N) if is_bf16 and M and K else (4*M*K+4*K*N+4*M*N) if role.startswith('HC_') else None
        tiled=(2*M*K*((N+127)//128)+2*K*N*((M+127)//128)+2*M*N) if is_bf16 and M and K else None
        mx=role in ['Q_A','Q_B','output_B','Engram_KV','shared_down'] or role.startswith(('output_A','shared_gate'))
        pipeline=(M*K*33/32+4*M*K+8*K*N+8*M*N+(8*K*N if role.startswith('output_A') else 0)) if mx and M and K else None
        out.append({'phase':s['label'],'role':role,'dispatch':int(r['Dispatch_Id']),'M':M,'N':N,'K':K,'seconds':seconds,'useful_TFLOPs_per_s':2*M*N*K/seconds/1e12 if M and K else None,'precision':edge,'logical_bytes':{'GEMM_once_payload':ideal,'GEMM_MT128_retiles_proxy':tiled,'MXFP8_conversion_pipeline_once_proxy':pipeline,'once_payload_divided_by_GEMM_GBs':ideal/seconds/1e9 if ideal else None,'retiled_proxy_divided_by_GEMM_GBs':tiled/seconds/1e9 if tiled else None},'grid':{k:r[k] for k in ['Grid_Size_X','Grid_Size_Y','Grid_Size_Z','Workgroup_Size_X']},'preceding_packets':[{'name':z['Kernel_Name'],'global_x':z['Grid_Size_X'],'dispatch':z['Dispatch_Id']} for z in rows[max(0,i-2):i]],'following_packet':[{'name':z['Kernel_Name'],'global_x':z['Grid_Size_X'],'dispatch':z['Dispatch_Id']} for z in rows[i+1:i+2]],'kernel':name,'confidence':'source+prepared metadata+bounded phase/order/conversion grids; not device argument tracing'})
    if 'prepare_member' in s['label']:assert (oa,kv,hc)==(8,3,2)
    else:assert (gu,ro)==(2,4)
a.output.write_text(json.dumps({'selected_phases':[x['marker'] for x in phases],'records':out,'limitations':['Selected layer8 member0/packed phases only; no extrapolated global per-role totals.','Sort by dispatch id; SDK CSV output order is not reliable launch order.','Gate vs up labels intentionally not resolved beyond two same-shape shared projections.','N2048/8192 full phases; indexer first-scoredN1023 reconstructed from Ropegrid and32heads.','Different layers may include Engram/other compression roles absent in layer8.']},indent=2)+'\n');print(a.output)
