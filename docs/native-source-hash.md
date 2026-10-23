# Native expert source SHA256

Native promotion still reads every official component into admitted pinned
storage, checks descriptor identity before and after reading, and records its
SHA256 before publication. Only its payload digest implementation changes:
the loader supplies existing `ds41::sha256` (OpenSSL EVP) to `OpenRange::read_into`.
The range reader's default scalar implementation and streaming SHA API remain
available to existing callers. OpenSSL failures throw through the existing
`SourceInvalid` boundary. No new dependency or global header link requirement
is introduced: the server already links `ds41_checkpoint`, which owns the
exported EVP helper and links Crypto.

A tiny single-thread CPU comparison on AMD495 hashed one official-sized
18,800,640-byte native expert. An initial isolated helper comparison measured
63.273ms scalar versus8.275ms EVP (7.65x); the maintained test linked to the
actual checkpoint helper measured46.918ms versus7.773ms (6.04x). These were
bounded CPU diagnostics while other profile work was active, not an end-to-end
prefill benchmark. The second result saves39.145ms per expert, corresponding
to approximately3.54–4.10 CPU seconds over1.7–1.97GB hashed. Wall-clock prefill
gain depends on overlap and shared package contention and must be qualified.
Both implementations produced digest
`a1664823770fe05babbfbe4ea1f7d663800f95363014d7299ae15d99ba01e0be`.

The maintained `ds41-official-source-hash` CPU test checks empty/abc/million-a
known vectors; scalar/EVP agreement at0,1,3,55,56,63,64,65,127,128,129,4096 and
18,800,640bytes; actual authenticated range reads; null hash rejection; and
propagation of a deliberately throwing hash callback. Optional `--bench`
prints three-sample medians. No full build or full model was run for this change.
