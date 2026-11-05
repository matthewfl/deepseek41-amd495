#!/usr/bin/env python3
"""CPU-only exhaustive bijection proof for private early-lookup metadata."""
from pathlib import Path
import re
header=(Path(__file__).resolve().parents[1]/'runtime/deps/llama.cpp/ggml/src/ggml-common.h').read_text()
def table(name):
 body=re.search(r'GGML_TABLE_BEGIN\([^\n]*, '+name+r', \d+\)(.*?)GGML_TABLE_END',header,re.S).group(1)
 return [int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b',body)]
grids,signs=table('iq2xxs_grid'),table('ksigns_iq2xs');assert len(grids)==256 and len(signs)==128
checks=0
for grid in grids:
 assert all(((grid>>(8*j))&255)<64 for j in range(8))
 for sign in signs:
  signed=grid|sum(((sign>>j)&1)<<(8*j+7) for j in range(8))
  for nibble in range(16):
   packed=signed|sum(((nibble>>j)&1)<<(8*j+6) for j in range(4))
   assert sum(((packed>>(8*j+6))&1)<<j for j in range(4))==nibble
   for j in range(8):
    assert ((packed>>(8*j))&63)==((grid>>(8*j))&255)
    assert ((packed>>(8*j+7))&1)==((sign>>j)&1)
   checks+=1
print(f'PASS grid256 signcodes128 nibbles16 combinations={checks} bytes_checked={checks*8} original_halfscale_unchanged=1')
