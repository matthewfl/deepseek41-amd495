#!/usr/bin/env python3
"""Compile/run the tiny CPU-only packed FFN metadata contract test."""
import argparse
from pathlib import Path
import subprocess
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--lib-dir',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1]
lib=a.lib_dir.resolve();binary=a.output.resolve();binary.parent.mkdir(parents=True,exist_ok=True)
subprocess.run(['c++','-std=c++20','-O0','-UNDEBUG','-Iruntime/src',
 '-Iruntime/deps/llama.cpp/ggml/include','bench/check_packed_prefill_ffn_graph.cpp',
 '-L'+str(lib),'-Wl,-rpath,'+str(lib),'-lggml-base','-o',str(binary)],cwd=root,check=True)
subprocess.run([str(binary)],check=True)
