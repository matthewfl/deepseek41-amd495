"""Serialized fresh-process HIP wait-mode screen. Caller must hold ds41-gpu.lock."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import threading
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--rounds',type=int,default=128)
    args=parser.parse_args()
    if not 1<=args.rounds<=512:parser.error('rounds must be1..512')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'runs.jsonl').exists():parser.error('refusing reused output')
    stop=threading.Event();base=Path('/sys/class/drm/card0/device');errors=[]
    def monitor():
        with (args.output/'power-metrics.jsonl').open('w') as saved:
            while not stop.is_set():
                try:
                    raw=(base/'gpu_metrics').read_bytes()
                    if len(raw)!=264 or raw[:4]!=bytes([8,1,3,0]):raise ValueError('unexpected gpu_metrics ABI')
                    row={'monotonic_ns':time.monotonic_ns(),'raw_hex':raw.hex()}
                    for name,offset,fmt in [('socket_mw',112,'I'),('gfx_mw',124,'I'),('core_mw',132,'I'),('gfx_mhz',174,'H'),('temperature_gfx_centi',4,'H')]:
                        row[name]=struct.unpack_from('<'+fmt,raw,offset)[0]
                    row['busy_percent']=int((base/'gpu_busy_percent').read_text())
                    saved.write(json.dumps(row)+'\n');saved.flush()
                except Exception as error:errors.append(str(error));return
                stop.wait(1)
    observer=threading.Thread(target=monitor);observer.start()
    deadline=time.monotonic()+65
    try:
        with (args.output/'runs.jsonl').open('w') as saved:
            index=0
            for fmas in (8,128):
                # Two pairwise ABBA blocks, identical work in every fresh process.
                for mode in ('auto','yield','yield','auto','spin','blocking','blocking','spin'):
                    command=[str(args.binary.resolve()),mode,str(args.rounds),str(fmas)]
                    completed=subprocess.run(command,capture_output=True,text=True,timeout=max(.1,deadline-time.monotonic()))
                    (args.output/f'{index:02d}-{fmas}-{mode}.stderr').write_text(completed.stderr)
                    if completed.returncode:raise RuntimeError(f'{command}: exit{completed.returncode}: {completed.stderr}')
                    row=json.loads(completed.stdout);row.update(index=index,command=command)
                    saved.write(json.dumps(row)+'\n');saved.flush();index+=1
                    print(index,mode,fmas,round(row['wall_s'],3),flush=True)
    finally:
        stop.set();observer.join()
        if errors:raise RuntimeError('power sampling failed: '+str(errors))

if __name__=='__main__':main()
