#!/usr/bin/env python3
"""Compile-only default-dispatch MXFP8 whole-op gate. No GPU execution."""
import pathlib,subprocess,json,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/iree-qb-mxfp8-reproduce-v1';p.mkdir(exist_ok=False)
source=pathlib.Path(__file__).with_name('iree_qb_mxfp8.mlir')
cmd=[str(pathlib.Path.home()/'.cache/ds41-envs/iree/bin/iree-compile'),str(source),'--iree-hal-target-device=hip','--iree-rocm-target=gfx1151','--iree-opt-level=O2','--mlir-disable-threading','--iree-hal-dump-executable-files-to='+str(p/'dump'),'-o',str(p/'qb.vmfb')]
r=subprocess.run(cmd,capture_output=True,text=True);(p/'compile.log').write_text(r.stdout+r.stderr);(p/'receipt.json').write_text(json.dumps({'command':cmd,'exit':r.returncode,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'GPU_execution':False},indent=2)+'\n');print(p);raise SystemExit(r.returncode)
