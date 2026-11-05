# Targeted layer8 baseline extraction

CPU session89171 terminal0. Extracted3822059520B from the exact preparedGGUF path in actualcapture receipt.command. No GPU/modelstartup/fullmodelhash. Source was openedonce; GGUFReader read metadata via /proc/self/fd, then8MiBpread chunks used sameFD. Tensor names/codecs/shapes/bytes checked exactly. Dev/inode/size/mtime/ctime unchanged aftereachprojection and beforemanifestpublication; reopenedpathstat also matchedretainedFD. Outputs fsynced before rename; manifestwrittenonlyafterallthreecomplete. Existingoutput retry was correctly rejected(exit1), nopayloadmodified.

Reproduce with privatePython3.12+numpy:

```sh
~/.cache/ds41-tools/rocprofiler-compute-venv/bin/python bench/extract_actual_roster_baseline.py \
  --capture ~/.cache/ds41-runs/actual-prefill-roster-v1 \
  --output ~/.cache/ds41-runs/actual-prefill-roster-v1/baseline-layer8
```

Output gate.bin/up.bin/down.bin and payloads.json. Payloads are NOT checkedintoGit. ExactSHA256/ranges/bytes_per_expert/sourceidentity/receiptSHA retained in manifest. Gate1,167,851,520B SHA dc58ad594a21e86235ad9cd4f93f303bc13bbfe0599c28726374e7a8f417a576; up samebytes SHA574870e159fbf5bd924e1792b4b3ceaf4bdccc91b6b36455563ac148c19b0cbb; down1,486,356,480B SHAcf35d15e7513304be10f86bbc996a3214b8dbbef7d20ecec0d25621d0d31b97b.

**Prepared-GGUF baseline-weight control with actual captured roster/input, epoch0 consistent, NOT authenticated captured payloads.** Currentextractionidentitychecks prevent concurrent sourcechange; they do not retroactively authenticate capture-time selecteddevicebytes. Originalsnapshot retains weights_saved=false/offline_replay_ready=false; this supplementarybaselineartifact does not rewrite that historicalreceipt. See prior epoch-zero sourceaudit for whybaselineassociation is plausible and whatbyteprovenance remainsmissing.
