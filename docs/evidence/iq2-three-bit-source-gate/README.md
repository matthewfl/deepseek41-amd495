# Exact three-bit IQ2 prepack: source/CPU gate, not a new GPU candidate

No kernel, build, GPU or production change. `tools/analysis/iq2_three_bit_gate.py` parses the canonical source tables and reads the85 actual selected-band route histograms. Source/input hashes and complete calculations are in receipt.json. This selected-band sample is not a whole-run routing census.

## Exactness and actual prior coverage

The six-value premise is correct: every byte of all256 IQ2XXS grid words is8,25 or43; the128 sign patterns produce six signed values. Encode magnitudeindex0/1/2 and signbit2 in three bits. Eight codes occupy24 bits;32 weights occupy96 bits. Original F16 scale and eight4bit subscales occupy6 more bytes/256weights:102B tight or104B with4-byte block alignment, versus original66B. Four-bit equivalents are134/136B.

CPU proof enumerates all256grids×128signcodes=32768eight-weight packets/262144 decoded values, with exact three-bit pack/unpack reconstruction. Each of eight metadata nibble positions is checked independently (disjoint fields). All65536 F16 bit patterns×16subscales×6 magnitude/sign combinations=6,291,456 cases have zero F32/BF16 bit mismatches **when the original associated operations are retained**: `(float(d)*(.5+nibble)*.25)*unsigned_magnitude*sign`. This includes CPU NaN/Inf bit-pattern handling, not GPU exceptional-value qualification. Folding the sign into the magnitude is a DIFFERENT association; the earlier proof qualifies that only for finite scales. There is no new weight quantization or BF16 shadow in this representation.

This exact102B/original-metadata format was not tested. However, the closest control is NOT just the signed-grid LUT: `iq2-nibble-qualified` already materialized exact four-bit signed-level codes plus precomputed F32 per32 scales (160B), removed consumer grid/sign global loads, used register/immediate permutes, retained original WMMA geometry/Korder and yielded exact fulloperator outputs. Its qualified ISA is247VGPR/zero private/unchanged55KiBLDS. GU150.860→152.521ms and wholeFFN235.522→239.455ms (overlap/no gain), paying5.704ms pack percall. Thus lookup removal itself IS tested; the new variable is smaller encoded traffic and restored scale arithmetic, not an untouched codebook-dependency mechanism. The later BF16-table/AoSoA/raw-packet controls also removed more decoding or substantially reduced request traffic without a material wholeFFN win.

## Bytes and actual reuse

GU contains92160 blocks/expert (23,592,960 weights). A BIG BM128, fullK5120 CTA owns two128-channel roles:

|Representation|bytes/256|GU/expert|logical encoded bytes/CTA|
|---|---:|---:|---:|
|original|66|6,082,560|337,920|
|3bit tight|102|9,400,320|522,240|
|3bit align4|104|9,584,640|532,480|
|4bit tight|134|12,349,440|686,080|
|4bit align4|136|12,533,760|696,320|
|tested4bit+F32scales|160|14,745,600|819,200|

These are encoded payload requests, not measured DDR transactions. The current tiny codebook is2048B plus128B signs; removing its *dependent loads* does not mean those lookup bytes were reaching DDR. Original encoding already has strong grid/sign correlation compression. Prepacking once does NOT remove repeated reads perBN128 tile; it increases bytes of every transformed read and adds the pack's original reads/new writes. Original baseline weights remain resident, so charge the full additional owner, not just the representation difference.

Across all85 selected histograms, compact route observations total2,872,707:

|hot selection|compact route fraction|fraction of compact Ntile decode payload|largest hot expert count/invocation|largest additional aligned3bit owner|
|---|---:|---:|---:|---:|
|Q>=256|56.95%|37.89%|61|584,663,040B|
|Q>=512|32.11%|20.40%|29|277,954,560B|
|Q>=1024|12.81%|7.84%|14|134,184,960B|

Ntile decode weighting uses ceil(Q/128) forBIG and ceil(Q/64) forSMALL according to each file's actual threshold; it does not count inactive descriptor capacity. Hot>=256 is entirelyBIG. This is a codec-work proxy, not a wall-time fraction. Native formats are excluded completely/disjointly. ForQ>=256 selected work, the85-snapshot logical original repeated payload is87.69GB; tight3bit repack+repeated payload182.61GB; tested160B repack+repeat275.93GB. Three-bit traffic is appreciably smaller than the prior control, but still2.08× baseline encoded traffic including repack. Q>=512 and1024 ratios are1.89× and1.73×. These are not DRAM measurements or full-run totals.

A13GiB transient phase cap could contain the largest584.66MB packed owner only if all *other simultaneously live* owners fit within13,373,980,672B, before additional maps/alignment/pack scratch. This subtraction is an ownership bound, not production admission proof. Existing phase/captured graphs/pool/input/hidden/down owners must remain charged, and expanded owners need the same immutable version lease through completion/capture fences. No host-available-memory argument makes this allocation free.

## Instruction/dependency discriminator and decision

Eight three-bit fields still need eight magnitude/sign extractions (some span32bit words), immediate/register mapping, eight byte/int→F32 conversions, original F32 products and eight BF16 RNE rounds per eight-weight packet. Retaining original metadata restores F16 scale conversion and associated subscale formation removed by the failed160B control. Three-byte eight-weight packets are not naturally aligned32bit loads: a32-weight12B packet spans three words, with two of its four24bit subpackets crossing a word boundary. A clean cooperative loader could avoid redundant fetches, but introduces distribution/shuffle instructions; it is not an existing free uint64 grid load.

The actual failed nibble ISA already replaces16 grid b64+16 sign byte lookups with32 register permutes across the static body, retaining128 signed-value conversions/96 bitfield extracts and all RNE work. The smaller format offers no demonstrated instruction reduction over that consumer; three-bit unpacking may add work. Arithmetic-only six-level lookup plus original scale cannot remove the remaining rounding population. Consequently there is **no evidence-backed2x GU/FFN bound** from this proposal, and it does not justify another GPU format variant now. This is not a proof every three-bit implementation is slow; the exact representation is correct and untested, but its new benefit is traffic reduction relative to a failed expanded layout in a regime already showing non-DDR bottlenecks. A future reconsideration would require evidence that the failed160B control is specifically limited by its encoded request delivery, plus a compiled lower-instruction/zero-private consumer gate; not another intuition-driven encoding sweep.
