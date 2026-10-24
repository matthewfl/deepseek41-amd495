# Exact replay block64 serialization

The shared production helper uses four unaligned SSE2 load/compare/movemask groups, with portable scalar fallback. Mode choice, prefix length, bitmap bytes, embedded-NUL name tails and ordered payload are unchanged. Sparse nonzero bytes are assembled into a bounded 64-byte local array and emitted once. No metadata is omitted or hashed.

The maintained screen uses this exact helper. 10000 parameter/name block pairs compare complete streams with the original scalar oracle: zero, dense, sparse tails, prefix/mode boundaries and random bytes. Six-slot hit/miss matching and sticky failure remain checked. Mode2 is existing 2KiB-buffered scalar encoding; mode3 uses identical buffer/sink and the new helper.

Rotated31-sample medians: 5000-node hit .551660→.398350ms (saving .153310), 7000-node hit .790010→.559000ms (saving .231010). Miss .549161→.395810 and .788261→.557671ms. Synthetic serialization only, no whole-model gain claimed. No GPU/native fixture executed for this leaf; integration replay tests remain required. Admission limits and byte format are unchanged.

Reproduce under shared flock by compiling tests/runtime/screen_replay_signature_cpu.cpp with g++ -std=c++17 -O3 -UNDEBUG and include runtime/deps/llama.cpp/ggml/src/ggml-cuda, then executing the binary.

Integration: source 2548802 was incorporated in runtime a4879a8. The coordinated native server/replay build passed, followed by the maintained eager-replay CTest in 1.65 seconds with no skip. Parent independently reran the CPU oracle: 5K buffered scalar .55050→new .39618ms; 7K .76795→.55083ms. These validate native replay compatibility and reproduce the bounded serialization improvement; they do not establish a whole-model TPS gain. No further full four-sequence qualification has run for this change.
