#!/bin/sh
set -eu
out=/home/llm-server/.cache/ds41-runs/iq2-integer-local-fence
flock -w 300 /home/llm-server/llm-lab/run/suite.lock timeout 90s \
 gdb -q -batch -ex 'set pagination off' -ex run -ex 'thread apply all bt' \
 --args "$out/control" > "$out/gdb.log" 2>&1
grep -q 'exited normally' "$out/gdb.log"
test "$(grep -c '^PASS ' "$out/gdb.log")" = 6
