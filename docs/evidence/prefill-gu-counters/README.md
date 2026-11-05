# Counter availability trial

Two bounded startup trials on2026-11-04 returned134 before kernel execution. Normal library ordering initialized HSA1.18; explicitly prepending the installed SDK libraries initialized HSA1.21. Both aborted with `aqlprofile API table load failed: HSA_STATUS_ERROR: A generic error has occurred.` The provider library exists, links cleanly and contains a gfx115x factory. This is not evidence of a rejected counter name, permissions cause, or kernel bottleneck. No counter groups were attempted afterward. No production files changed.

`retry.sh` records the exact second command; logs preserve both failures. The existing frozen8192-row mixed bulk fixture selected graph-replayed compact GU dispatches using SDK pause/resume markers. No weights/model initialization or compilation was added. Shared GPU flock released on both exits. Installed SDK lacks the `rocprofv3-avail` helper, so wrapper `--list-avail` is independently unavailable.

Next step is a working matching AQL provider, then bounded SQ/VALU/LDS/GL2C groups; duration traces alone cannot separate codec cost from LDS stalls or cache traffic.
