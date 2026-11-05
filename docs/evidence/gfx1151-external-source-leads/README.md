# External source leads checked during prefill work

Checked 2026-11-04. These are leads, not measurements on this machine.

[Strata issue3861](https://github.com/Niko1221/Strata/issues/3861) reports approximately24–24.5TF/s library BF16 GEMMs on a395, versus roughly9.6–9.8TF/s for its generic custom WMMA kernel. Different matrix sizes, Windows software and model make its token rates unsuitable for comparison with our DS41 run. It supports checking libraries before assuming a generic handwritten tile beats them; it does not provide a demonstrated40TF/s memory-inclusive GEMM for our shapes.

[The Strix Halo optimization journal](https://raw.githubusercontent.com/pwilkin/strix-halo/main/journey.html) describes route-bounded MoE storage enabling larger microbatches, plus fused hyperconnection passes. The model is Qwen3.8-Next-Flash, not DS41. The relevant design lead is bounded actual-route storage rather than allocating every expert's full token capacity. Our existing routed FFN already compacts routes; verify any remaining expanded activation owners before proposing a port. Its reported token rates do not establish our target.

No source was copied and no runtime was changed from these leads. Current work remains actual allocation-peak qualification, wider batch admission, and exhaustive existing-library coverage.
