# Estimated traffic with matching active durations

All volumes use decimal units. These are logical operand payloads, not measured DDR traffic. Full interpretation, FLOPs, counter measurements and target budgets are in [the stage ledger](../../prefill-stage-ledger.md).

| Component | MB/prompt token | Estimated GB | Active seconds | Logical GB/s while active |
|---|---:|---:|---:|---:|
|Routed FFN including prep/combine|75.983|39,837.0|495.854|80.3|
|Dense GEMMs|119.215|62,502.9|270.082|231.4|
|Attention|65.788|34,491.9|148.304|232.6|
|Indexer scoring|42.487|22,275.6|49.560|449.5|
|Modeled subtotal|303.473|159,107.4|963.799|165.1|

Other GPU time is 191.406 s and outside-kernel time is 195.216 s, closing to 1350.421 s. Their traffic is unknown, not zero. Sum bytes and durations before dividing; do not sum active GB/s.

Correction: the actual indexer variant reloads key fragments (`CACHE_B=false`, F32 query); its source model is 388 bytes/rectangle pair. This supersedes the earlier cached-B range and the earlier whole-wall 104–107 GB/s logical estimate. The corrected modeled subtotal divided by full wall time is 117.8 GB/s. Cache-served repeated loads explain why logical active rates can exceed the 245.314 GB/s streaming reference without implying such DDR bandwidth.
