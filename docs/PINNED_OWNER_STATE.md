# Bounded pinned registry state

The production mixed-registry factory allocates its object and CPU policy state
from a16MiB anonymous, page-aligned mapping. `mlock` must succeed before any pool
or registry object is constructed. There is no pageable allocation fallback.
The loader reserves the entire16MiB in its initial host admission ledger, outside
the optional expert-payload budget. The complete mapping stays locked, including
free reusable pool slots; allocated-object bytes are not the physical charge.

The pool object, bounded upstream bookkeeping and synchronization primitives live
inside that mapping. A synchronized PMR pool recycles nodes and vector blocks;
its upstream cannot exceed the mapping. Pool locking surrounds allocator work
only, never source IO, GPU event waits, HIP allocation/free or kernel execution.

Pinned production registry allocations cover:

* Layer objects and baseline/active version arrays, usage counts/frequencies.
* Layer map, hot-key roster, request/ready/release queues, retired-version list.
* Outstanding/demotion/retry sets, retry timing/attempt maps, wanted priorities.
* Temporary candidate, retry, blocked and ranking containers on owner boundaries.

The public direct constructor remains compatible with architectural fixtures;
its caller-supplied object storage is not automatically locked. Production uses
`create_pinned`, whose custom deleter retains the arena through registry teardown
and object deallocation. Registry teardown stops the pressure monitor, joins the
worker and waits for GPU events before its member containers and arena disappear.
Lock/admission failure aborts startup. Runtime metadata exhaustion pauses loading,
reports the failure and rejects further inference boundaries; it retains resident
baselines and does not retry through pageable metadata or further pool allocations.

This is targeted registry coverage, not a claim that the complete process is
nonpageable. The source index, worker JSON parser, monitor allocation, libc/HIP
internals and existing expert-storage wrapper/shared-pointer control blocks remain
outside this arena. The wrapper's expert payload is already independently pinned.
Other engine/graph CPU metadata is explicitly outside this change. The old23MiB
heap swap cannot be attributed to individual objects from `smaps`, and this patch
does not claim to reclaim those exact pages or force process VmSwap to zero.

CPU validation (`c++ -std=c++17 -O2 -pthread adaptive/check_pinned_owner_pool.cpp`):

* Actual `/proc/self/status` VmLck increases by exactly16,777,216 bytes, and returns
  to its original value after all containers/pool are destroyed.
* A CPU fixture with forty layers of384 records mirrors the registry version/usage
  layout and verifies those containers inside the mapping. It does not instantiate
  the HIP-backed production registry; the production header received a syntax
  check, and actual factory/pool integration still needs the next GPU/model run.
* All15,360 experts populate wanted and retry containers for256 complete churn
  cycles, with stable upstream consumption after warmup;64-candidate ranking and
  hot-victim ranking use the same resource. Total upstream high-water is10,547,416
  bytes, below16MiB. An earlier flat-array2000-cycle run used8,876,296 bytes.
* Concurrent allocation/recycle on two threads succeeds. An oversized allocation
  throws `bad_alloc` rather than allocating elsewhere; a later small allocation
  still succeeds.
* A child process with RLIMIT_MEMLOCK=0 fails closed at pool creation.
* Existing hot-policy100-roster oracle and priority-decay CPU checks pass. The
  complete registry header passes a CPU-only C++ syntax check with HIP headers.

No GPU test, model run or shared-library mutation was performed for this change.

Source commit: `d45cf35` in `~/ds41-lucebox-owner-pinned`. This CPU-qualified change has not yet entered a full-model throughput run.
