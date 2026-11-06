import pathlib,subprocess,os,fcntl,json
r=pathlib.Path.home()/'.cache/ds41-runs/iq2-single-projection-att';binary=r.parent/'iq2-single-projection-math/control';sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';provider=r.parent/'iq2-gu-att/provider';env=os.environ|{'LD_LIBRARY_PATH':':'.join(map(str,[binary.parent,provider,r.parent/'prefill-gu-counters/provider',sdk/'lib',pathlib.Path('/opt/rocm/lib')]))};base=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-buffer-size','67108864','--att-shader-engine-mask','1','--kernel-trace','--disable-signal-handlers','true','--output-format','csv']
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as l:
 fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for arm,regex,n in [('canonical','mmb_routed_glu_kernel<128, 128, 32, 64, 48, true>',3),('single','^single_projection_ring',11)]:
  out=r/arm;out.mkdir(exist_ok=True);cmd=['timeout','120',*base,'--kernel-include-regex',regex,'--kernel-iteration-range',str(n),'--output-directory',str(out),'--output-file',arm,'--',str(binary)];(out/'command.json').write_text(json.dumps(cmd,indent=2));
  with (out/'driver.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
