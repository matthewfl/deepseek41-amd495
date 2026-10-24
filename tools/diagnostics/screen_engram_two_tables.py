#!/usr/bin/env python3
"""Bounded serial/combined Engram I/O screen. No GPU/model initialization."""
import argparse, fcntl, pathlib, subprocess
p=argparse.ArgumentParser()
p.add_argument('model',type=pathlib.Path)
p.add_argument('--native-root',type=pathlib.Path,default=pathlib.Path('/home/llm-server/ds41-adaptive-runtime'))
p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('build/engram-two'))
a=p.parse_args();r=pathlib.Path(__file__).resolve().parents[2];o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
with open('/home/llm-server/.cache/ds41-gpu.lock','w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 subprocess.run(['c++','-std=c++17','-O2','-DLUCE_HAVE_LIBURING','-I'+str(a.native_root/'runtime/src'),str(r/'tests/runtime/screen_engram_two_tables.cpp'),str(a.native_root/'runtime/src/common/platform_io.cpp'),str(a.native_root/'runtime/src/common/platform_io_uring.cpp'),'-luring','-pthread','-o',str(o/'screen')],check=True)
 for mode in ('warm','cold'):
  with (o/(mode+'.csv')).open('w') as f:subprocess.run([str(o/'screen'),str(a.model.resolve()),mode],stdout=f,check=True,timeout=30)
