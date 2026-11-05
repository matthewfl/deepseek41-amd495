# BF16-table load-address audit (offline)

The retained consumer is `~/.cache/ds41-runs/actual-iq2-bf16table-source/nibble-actual.cu`, `nibble_tile_gemm_glu::load_regs`: `row=tid/8+i*32`, `il=(tid&7)>>1`, `parity=tid&1`, four `i` values,256threads,80K64 stages. Each warp accesses four weight rows. Each row supplies eight4B code packets and two8B tables per stage; table reads duplicate across four lanes. Gate/up have separate owners; all counts below are **one role**. Current row stride is20×192=3840B. Original IQ2 block size is66B/256values (not76).

The proposed address-only arrangement has four rows per K64 tile:128B codes followed by64B tables, tile index `(row/4)*80+ks`. The script enumerates every lane, packet and stage rather than asserting hardware cache-line size.

| Hypothetical bucket | Current warp code+table buckets (stage0) | AoSoA warp (stage0) | Current CTA80-stage instruction bucket sum | AoSoA sum |
|---|---:|---:|---:|---:|
|32B|4+4|4+2|20480|15360|
|64B|4+4|2+1|20480|7680|
|128B|4+4|1+1|20480|6400|

The192B tile alternates128B phase: AoSoA odd tiles need2code+1table128B buckets, versus1+1 on even tiles. Current and proposed layouts both have exactly491520unique bytes per role/CTA across all80stages. Thus perfect retention across stages erases the compulsory-byte difference: current row-major table buckets are reused over adjacent K64 stages, while the proposed layout consumes each tile's packets together. Bucket sums are **not cache misses, DRAM bytes, or timing fractions**. They omit activation traffic and cross-CTA/expert reuse; gate/up doubles weight sums.

Parent's actual GCEA hot consumer reports20.999GB read requests versus approximately4.972GB descriptor-repeated encoded weights plus the separately estimated activation reads. This is compatible with request amplification, but does not identify the service granule, cache-hit path or explain all excess. The low separately collected SARB busy percentage is not proof of bandwidth saturation. The address audit cannot promise the ratio of bucket counts as a traffic or runtime speedup.

Earlier unchanged-IQ2 SOA control (`bb92da7`/`76994b9`, `docs/evidence/iq2-soa-gu-control`) gained only2–3% on eight synthetic experts. That is relevant negative evidence, but not the same mechanism magnitude: it retained66B blocks, scalar decoder/table work, and different subword/alignment behavior. This192B consumer replaces dependent global grid/sign lookup with much larger row-strided local magnitude-table payload; the new actual counters show substantially increased requests. One unchanged-codec AoSoA address control is justified as a traffic discriminator, not a new format or a predicted2× win. Preserve selector arithmetic, geometry, inputs, descriptor/tail behavior and exact outputs; compare hot-consumer requests and end-to-end gather/pack-inclusive time. No implementation or GPU work is part of this audit.

Reproduce: `python3 bench/audit_bf16table_addresses.py`. `counts.json` records exact enumeration and limitations.
