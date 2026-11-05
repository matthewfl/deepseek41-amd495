# Packed shared-expert projections

Source candidate based on e21569c. The high-level packed FFN adapter now joins
member-normalized columns once, evaluates one shared gate/up/down branch at
total rows, and passes the same normalized tensor to routed bulk FFN. Shared
member views select contiguous column ranges; the compositor consumes the
packed shared result directly without concatenating those views. Normalization,
learned/hash routing, captures, request/position identities and journals remain
per member. One-member geometry is unchanged.

MXFP8 still takes the established exact BF16 weight decode, BF16 activation
rounding, F32 accumulation and established result boundary. No precision mode
or kernel is changed. Wider GEMM geometry can change float payloads, so strict
bitwise equality is retained for normalized inputs, IDs, routing and journals;
shared/final output comparisons explicitly report NMSE/maxabs and use bounded
numerical tolerance. This does not establish model quality.

Allocation sizing already invokes this exact high-level adapter through
`deepseek4_size_packed_prefill_ffn`: the updated graph is measured by existing
gallocr/pool and finite-family schema checks. No floor constant, capacity,
external classification or admission guard is weakened. New actual receipts
are required before activation; shared BF16 scratch grows with total rows and
must not be inferred to fit from old per-member receipts.

CPU composition test passes for1..4 unequal members, verifies shared/bulk input
identity, exactly one shared branch, independent captures and malformed packed
shape rejection. The production graph translation-unit build, fresh metadata
receipt and GPU numerical test remain pending while the128K serving run owns
the GPU. No performance or qualification claim.

After release, compile the existing fixture against this source and paired
unchanged-ABI libraries under the shared flock; then run with:

```
DS41_PACKED_SHARED_MXFP8=1 DS41_PACKED_SHARED_ROWS=512 <fixture>
```

The fixture uses actual production-sized5120/2304 shared matrices with finite
random MXFP8 payloads and real384-expert compact/native bulk kernels, comparing
four original independent cached FFN graphs. It separately retains/compares
shared outputs so routed expert output cannot hide shared-branch error. It
checks exactly three shared GEMMs, graph node count/metadata use, learned/hash
routing, active mixed4/16 formats, all independent journals and full graph
capture/replay. Default F16 and unequal96/97/98/99 cases remain available.
