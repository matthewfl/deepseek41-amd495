# Actual64K query-union break-even

CPU-only analysis of12 complete metadata/payload pairs: four streams×selection sources2/8/14,512queries each at positions65024..65535. Context frontier65536, ratio2 compressed frontier32768. **This is64K context, not65536 compressed rows or128K evidence.** Actual128K capture is pending. All payload sizes and512distinct nonnegative IDs/query validate; SHA256s are in receipt. Raw128 windows were not captured and are added analytically:129 union rows/group2,131/group4, separate from compressed identities.

All adjacent sliding groups within each captured window are evaluated (511/group2,509/group4). This samples a prospective grouping distribution; fixed nonoverlapping pairing may differ.64-key tile rounding is charged; dot amplification is Urounded/640 because every query computes the full union. Ideal fetch reuse is g*640/U, before padding/cache/packing.

|Group|Mean compressed union|Mean total union|Mean64-rounded union|Mean dot amplification|Ideal fetch reuse|TF/s to halve QK/PV|TF/s optimistic half attention|
|---|---:|---:|---:|---:|---:|---:|---:|
|2|812.270|941.270|972.660|1.520|1.380|23.092|29.686|
|4|1319.115|1450.115|1481.566|2.315|1.796|35.173|45.218|

Throughput thresholds use current full-run issued QK/PV7.597TF/s as a scope-labeled proxy, not a64K-only matched measurement. They exclude every adapter cost. Optimistic half-attention uses2.571122× QK/PV acceleration and assigns the12.743s other-attention remainder zero cost; complete-family requirements are higher. Group2 needs21.41–24.96TF/s to halve QK/PV across file means, and27.53–32.08TF/s for the optimistic half-stage budget. Group4 is worse in arithmetic despite more ideal row reuse. These data do not support claiming an easy2× attention win. No hardware roof or physicalDDR claim.

## Per stream/source, group2

|Stream|Source|Union incl.raw mean|Rounded mean|Amplification mean|min..max|Ideal reuse mean|Half QK/PV TF/s|
|---|---:|---:|---:|---:|---|---:|---:|
|0|14|1020.11|1051.18|1.6425|1.30..1.80|1.264|24.96|
|0|2|942.16|973.90|1.5217|1.20..1.80|1.372|23.12|
|0|8|894.53|925.43|1.4460|1.20..1.80|1.441|21.97|
|1|14|999.00|1030.89|1.6108|1.30..1.80|1.291|24.47|
|1|2|921.44|953.36|1.4896|1.10..1.80|1.423|22.63|
|1|8|906.57|939.46|1.4679|1.20..1.70|1.423|22.30|
|2|14|1018.64|1050.80|1.6419|1.30..1.80|1.264|24.95|
|2|2|940.13|970.40|1.5162|1.10..1.80|1.375|23.04|
|2|8|888.23|918.67|1.4354|1.20..1.70|1.451|21.81|
|3|14|980.64|1013.10|1.5830|1.20..1.80|1.318|24.05|
|3|2|913.04|942.84|1.4732|1.10..1.80|1.453|22.38|
|3|8|870.75|901.89|1.4092|1.20..1.70|1.482|21.41|

No build/GPU or runtime change. Capture analysis ran in under one second; source script and full per-file group2/4 min/max/p95/thresholds are retained. Final128K conclusions must await its complete files.
