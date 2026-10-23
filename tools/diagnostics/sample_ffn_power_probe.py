import pathlib,struct,time,json,subprocess,os
out=pathlib.Path('/home/llm-server/.cache/ds41-runs/ffn17/power-probe')
f=open(out/'metrics.jsonl','w');base=pathlib.Path('/sys/class/drm/card0/device')
def sample(phase):
 b=(base/'gpu_metrics').read_bytes(); assert len(b)==264 and b[:4]==bytes([8,1,3,0]);d={'monotonic_ns':time.monotonic_ns(),'phase':phase,'raw_hex':b.hex()}
 for name,offset,fmt in [('socket_mw',112,'I'),('gfx_mw',124,'I'),('core_mw',132,'I'),('gfx_mhz',174,'H'),('gfx_limit_mhz',224,'H'),('temperature_gfx_centi',4,'H')]:d[name]=struct.unpack_from('<'+fmt,b,offset)[0]
 d['throttle']=dict(zip(['prochot','spl','fppt','sppt','thermal_core','thermal_gfx','thermal_soc'],struct.unpack_from('<7I',b,228)));d['busy_percent']=int((base/'gpu_busy_percent').read_text());f.write(json.dumps(d)+'\n');f.flush()
sample('before');time.sleep(1);sample('before')
env=dict(os.environ,DS41_PROBE_N='1024');log=open(out/'benchmark.log','w');p=subprocess.Popen(['/home/llm-server/ds41-adaptive-runtime/build/server/ds41-bench-mixed-ffn'],env=env,stdout=log,stderr=subprocess.STDOUT);start=time.monotonic()
while p.poll() is None:
 sample('running')
 if time.monotonic()-start>25:p.terminate();break
 time.sleep(1)
try:rc=p.wait(timeout=2)
except subprocess.TimeoutExpired:p.kill();rc=p.wait()
sample('after');time.sleep(1);sample('after');print('returncode',rc,'seconds',time.monotonic()-start)
