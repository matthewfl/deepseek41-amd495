# 2048-row physical readmission retry

The unchanged 2048-row configuration passed startup admission (178.802 GiB available, 178.511 GiB required) but **failed physical readmission after the full baseline loaded**. Available memory was 27,588,694,016 bytes; mandatory fixed storage plus execution floor plus the unchanged 8 GiB guard required 28,326,076,416 bytes. Shortfall: **737,382,400 bytes / 703.223 MiB**. No requests ran and no TPS was measured.

Both launcher and readiness controller exited1. The controller had been replaced before readiness to resolve both sides of a symlinked binary-path comparison; the server was not restarted or interrupted by that correction. The frozen binary was the same qualified PAD8 build used by the earlier1024-row screen, with only the requested chunk changed.

Do not retry by reducing capacity, removing the host guard or hoping for incidental headroom. The next memory investigation compares conservative graph-temporary sums with verified actual allocation peaks and complete owner lifetimes. The earlier4096-row refusal used the ordinary full-context path and does not establish a bounded-cohort floor.
