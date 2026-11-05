#!/bin/bash
set -euo pipefail
cd /home/llm-server/ds41-grouped-output-batched
/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 -std=c++17 -include type_traits -c bench/raw_wmma_issue.cpp -o /home/llm-server/.cache/ds41-runs/raw-wmma/probe.o
/opt/rocm/bin/hipcc --offload-arch=gfx1151 /home/llm-server/.cache/ds41-runs/raw-wmma/probe.o -o /home/llm-server/.cache/ds41-runs/raw-wmma/probe
gdb -q -batch -ex run --args /home/llm-server/.cache/ds41-runs/raw-wmma/probe
