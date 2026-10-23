# Prefill arena failure: grouped MXFP8 transient tail reuse

Independent source audit only. No implementation, build, GPU test or NVMe
reads were performed. Actual failure artifact:
`~/.cache/ds41-runs/decode17-normal-arena-no-unused-q8-q4/gdb.log`.
The one-token warmup succeeds; cold prefill then fails with:

```text
request=8388608 lifetime=transient T=380948480 M=0
 t_bump=378785792 m_bump=0 owners=3
```

The541-node graph dump identifies the grouped attention output-A projection:
node522 is `blk.0.attn_output_a.weight`, reshaped native
MXFP8[4096,1024,8,1]; node536 is its `MUL_MAT`, output
F32[1024,4096,8,1]. This is eight sequential groups with K4096,N1024,C4096.

The generic matrix wrapper allocates a persistent packed F32 input before its
`i0 < ne13*ne12` loop. The qualified native path reuses one group's pack:
4096*4096*4=64MiB. Each inner BF16 BLAS invocation allocates:

| Allocation | Raw bytes | Producer cold/page charge |
|---|---:|---:|
| Outer packed F32 activation | 67108864 | 70467584 |
| Inner BF16 weight | 8388608 | 8810496 |
| Inner BF16 activation | 33554432 | 35233792 |
| Inner BF16 output | 8388608 | 8810496 |

The three inner owners are destroyed after each invocation; the outer pack
remains alive across all eight groups. The arena planner only rewinds its
transient bump when **every** transient owner is gone. Thus it fails to reuse
freed inner tails while the outer pack remains, despite the producer sizing
correctly modeling one simultaneous inner invocation.

Before allocating the sixth group's BF16 output, its bump is exactly:

```text
70467584 + 5*(8810496+35233792+8810496) + 8810496+35233792
= 378785792
```

That matches the actual failure byte for byte. The next raw8MiB request needs
another8810496 charged bytes, exceeding the remaining2162688bytes. The three
live owners are the outer pack plus the sixth group's weight and activation.
There is no need to posit an extra output temporary or unexpected BLAS buffer.

This operation's actual simultaneous producer peak is:

```text
70467584 + 8810496+35233792+8810496 = 123322368 bytes
```

It is below the graph's global transient bound380948480bytes, driven by a
larger projection. Increasing the global budget or summing all eight sequential
inner invocations would hide allocator fragmentation rather than correct
producer sizing.

A transient tail-reclaim/checkpoint repair can restore the bump to the highest
still-live transient allocation after a suffix is freed. Releasing inner output,
activation and weight then returns it to the still-live outer pack's end;
the next group reuses that suffix. Retained memo offsets/ownership must remain
unchanged, and no live interval may be overlapped. This preserves the existing
producer peak and physical cap. Stream0 ordering supplies the same reuse order
as the ordinary eager pool. The arena agent owns the repair and model-free
reproducer; this audit makes no passing numerical or GPU qualification claim.
