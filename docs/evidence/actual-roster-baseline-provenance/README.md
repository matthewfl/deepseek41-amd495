# Epoch-zero actual roster and prepared baseline provenance

Read-only source audit; no extraction/GPU/build. Captured layer8 roster reportedly all384 format16, epoch0, T8192. This is consistent with initial prepared-GGUF compact weights, but epoch is not a cryptographic payload identity.

Loader deepseek4_loader.cpp3680 initializes all formats16 and firstthree pointerplanes to ffn_gate/up/down_exps.tensor.data +expert*nb2, then binds registry. AdaptiveMixedRegistry::bind_layer532 builds baseline/preferred/active from theseaddresses; Layer.epoch initializes0. active_prefill_layer_snapshot686 validatesformats/pointers/ownership, retains activeStorage and cataloggroupleases, and returns layer.epoch. Publication.cpp232 updates activeVersion and245 advancesepoch; no epoch-reset mutation found. Even fallback/preferred publications advanceepoch, so allformat16alone does NOT implyinitialbytes, while epoch0 materially strengthens that interpretation.

VMM catalog can unload/reload physicalgroups without registryepoch advance. Its bound source is VmmBaselineSource retained read-only GGUFfd, initial specs derived from exact data_offset+tensor_offset, perexpertstride. Everyload checks dev/inode/size/mtime/ctime and preads those immutable spans; canonical_file is shared_ptr<const CanonicalExpertFile>. bind_baseline_catalog is beforeownerexecution/coverageworker. No source-path arbitraryreplacement at unchangedepoch was found. Residencyreplacement itself therefore does not undermine baselinebyteequivalence, assuming unmodifiedcorrectproducer and no externaldevicewrite.

Still missing from rosterreceipt: actualprojectionbytehashes, canonicalFD identity/manifest link, and durable selectedStorageidentity. Hostpointeraddresses and epoch0 alone cannot authenticate post-process bytes against a reopened path. Honest replaylabel until resolved: **prepared-GGUF baseline-weight control with actualcapturedroster/input; epoch0 consistent with initialbaseline**, not provenbyteexactselectedversionreplay.

Exact layer8 tensor inventory (/tmp/ds41-roofline-tensors.json):

|Tensor|Codec|Shape|Bytes|
|---|---|---|---:|
|blk.8.ffn_gate_exps.weight|IQ2_XXS|5120,2304,384|1167851520|
|blk.8.ffn_up_exps.weight|IQ2_XXS|5120,2304,384|1167851520|
|blk.8.ffn_down_exps.weight|Q2_K|2304,5120,384|1486356480|

GU pair2335703040B; total3822059520B (~3.56GiB), not2.8GB. Confirm currentpreparedfile metadata beforeextracting; inventory is not itself sourceauthentication.

Existing exact-byte extractiontemplate: tests/runtime/extract_mxfp8_probe_weights.py imports bundled gguf-py/GGUFReader, reads tensor.data.view(uint8), preservescode/scalebytes and SHA256. It currently selectsMXFP8dense roles and must NOT be used unchanged forcompactexperts. Native bench/extract_prefill_native_payloads.py reads format4officialsixcomponentindex and is also inappropriate. A future small extractor should exactmatch thethree names/codecs/shapes above, stream rangehashes, recordsourcepath/stat/metadatahash and perexpertstride. No second152GBresidentstartup needed; CPU-only targeted3.82GBread suffices for a baseline-weight control. Exactselectedpayloadclaim needs capture-timehash or verifiedretainedcanonicalFDprovenance, not relabeling.
