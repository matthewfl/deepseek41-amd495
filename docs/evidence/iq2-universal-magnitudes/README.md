# A universal exact IQ2 magnitude table across the model

Compile-only discriminator; no GPU work or production change. This is distinct
from the failed per-expert/per-call expanded tables: one table indexes **all
65536 F16 scale bit patterns ×16 subscale nibbles**, storing the three canonical
BF16 magnitudes and one padding half in eight bytes. It costs8MiB plus512 guard
bytes for the process, keeps the original66-byte IQ2 blocks and current selector/
sign layout, and requires no model-specific reencoding or per-layer rebuild.

The measured current GU trace and source repeatedly construct those same three
magnitude values from a finite scale domain. Sharing this domain lookup across
experts/layers could remove their F32 scale/magnitude/rounding work without
expanded expert weights, lane exchanges or a producer on every inference call.
It adds a dependent global lookup per packet, however; cache footprint, issue and
completion latency may erase the benefit. GPU-agent L3 capacity does not prove
residency, and low measured warm DDR rates do not imply free table accesses.

## Preparation and initialization contract

`bench/prepare_iq2_universal_magnitudes.py --output NEW [--compile]` extracts only
the required production helper prefix and a fixed guarded-cache consumer. It
compiles in3.47seconds. An initialization kernel computes every table entry with
the original associated F32 expression and BF16 rounding. Its startup cost must
be reported separately; initialization must fence before any consumer, and the
module/cache must outlive every graph/read. This is one model-independent
module-lifetime initialization, not an uncharged per-expert transformation.
The8,389,120-byte BSS symbol includes a256-byte guard on each side. It is not
production workspace admission proof.

All finite-F16/subscale entries must match an independent canonical calculation,
including signed zeros, packed padding and both guards, before testing full GU.
The complete original F32/BF16/188,743,680 independent decoded-weight-word/FP64/
immutable checks at q128/q341 remain required. No tolerance, expert policy,
activation precision or matrix ordering is changed. A complete GU gain >=1.25x
at both sizes, positive both ABBA rounds, is required before any mixed FFN or
model run. The compact BIG GU share is154.7seconds in the current trace; a
hypothetical1.5x there saves only51.6seconds, not the whole1000-TPS gap.

## Initial resource failure and bounded static followup

Current baseline metadata has253logical VGPRs; candidate256. Both actual kernel
descriptors encode256 in eight-word units, have46SGPRs and55,296bytes LDS. This
field is distinct from device-specific physical allocation; the original plan's
264 wording conflated the two. Both kernels have16static WMMAs in the repeating
K16 body (64 across a full K64 stage); the initial plan's “64static” wording must
not be used as an instruction-identity claim.

The candidate has8private bytes allocated and one actual four-byte spill, with
one scratch store and one reload. Thus **the original zero-private/spill gate
fails**. No GPU test has run, and this is not labeled a passed resource gate.

A subsequent static assembly CFG audit finds the store in `.LBB17_58` and reload
in `.LBB17_124`, outside all cyclic components. The function has395basic blocks,
51cyclic blocks and no indirect control instruction. On this CFG each spill
site can execute at most once per CTA, rather than once per K stage. That
bounds explicit scratch payload to at most eight bytes/thread/call, or2048bytes
per256-thread CTA, before memory transactions. It is not a dynamic traffic or
latency measurement. Register allocation and LDS do not worsen.

This gives a specific basis for a **pre-runtime controlled exception** to the
zero-spill heuristic, if the next numerical preparation proceeds: test this same
frozen candidate including the spill, retain the failed initial gate, and require
all original numerical, ownership and1.25x timing gates. No resource-descriptor
patch, register clamp or geometry/scheduler sweep is justified. The exception
would not assert the spill is free, nor rely on a profile field to predict time.
GPU numerical and complete timing evidence are still missing at this checkpoint.
