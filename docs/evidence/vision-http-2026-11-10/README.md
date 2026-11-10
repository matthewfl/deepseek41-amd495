# HTTP image qualification — 10 November 2026

Successful run: `eaa7e48c` on the existing gfx1151/192 GB machine, balanced power
mode unchanged. `runtime-v9.json` records the server hash and exact launch config.
Build used at most 32 threads and the shared GPU lock. GDB remained attached.
No performance optimization unrelated to image support was resumed.
After qualification the server was intentionally interrupted under GDB; its
batch wrapper returned 255 and printed the interrupted stacks. This shutdown
is not recorded as a model crash or a normal process-exit benchmark.

`results-v9.json` is the unedited basic screen receipt: six of seven responses
passed, with the hand-drawn K7 OCR failure retained. Every transport, color,
ordering, text regression and load/unload/reload requirement passed.
`extra-v9.json` records concurrent requests, JPEG, conversation history, invalid
input recovery and all streaming content/timestamps. `photo-ocr-v9.json` retains
the additional photograph and normal-font OCR answers. `cancel-v9.json` records
client disconnect after first streamed content, followed by a successful text
request. `final-metrics.json` shows zero baseline demand loads, demand waits,
reclaimed/reloaded bytes, missing experts and process swap. The encoder had
unloaded again by that final sample.

The server ran with the prepared official target and draft, `vision=true`,
`mtp=true`, two slots, context capacity 73728, requested chunk 2048, and 32 CPU
threads. Admission selected the 1280-row image fallback. Image requests use AR;
text still uses MTP. This is short-prompt functional qualification, not a new
long-context throughput benchmark.

## Reproduction

Start the public server manually with the recorded configuration. Startup reads
approximately 166 GB from storage and took several minutes. Do not count that
startup as image-request time.

```sh
.venv/bin/python tools/qualify_vision.py --output /tmp/vision-results.json
.venv/bin/python tools/qualify_vision_extended.py --output /tmp/vision-extra.json \
  --jpeg-fixture /path/to/red-circle.jpg
```

The first script expects a freshly started, unloaded encoder; the 65-second idle
interval checks the production 60-second retirement policy. Circle inputs and
the crude OCR image are generated in the script without third-party Python
packages. The JPEG fixture was the red-circle input converted to RGB JPEG.

Natural photograph source:
https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/coco_sample.png

Its SHA256 is in `photo-ocr-v9.json`. It shows two cats and two remote controls;
the exact prompt and answer are retained there. Standard-font OCR used a white
768×384 RGB canvas, Pillow 13, AdwaitaSans-Regular.ttf at 128 pixels, black
`HELLO 123` at (60,100). PNG hashes are retained. Neither fixture is a runtime
dependency, and the photo is not redistributed here.

The disconnect probe sends a red-circle image with “Describe the image at
length.”, temperature 0, reasoning disabled, max_tokens 512 and streaming enabled.
It closes the response after the first nonempty content delta, then asks
“What is 6 + 7? Reply with just the number.” with max_tokens 8. The reply was 13
in 1.58 seconds. This tests recovery after a mid-generation disconnect; it does
not assert immediate cancellation inside a running encoder graph.

Raw GDB and build logs and local fixtures remain in
`~/.cache/ds41-runs/v41-vision-http-v1/`. Earlier v4–v8 runs found real integration
and memory-admission defects. In particular, v8 produced correct colors but
thrashing expert residency caused 27–117-second latencies. Those timings are
rejected. The 3 GiB bounded encoder allowance plus the proven 1280-row fallback
resolved the observed baseline churn; successful v9 receipts are the results
reported in the public image document.

## Scope

This screen establishes useful image-dependent behavior and bounded dynamic
encoder residency, not comprehensive vision accuracy or equivalence to the full
unquantized model. The crude OCR failure is not removed or counted as a pass.
The reference encoder comparison and maximum-grid component tests are recorded
separately in `../v41-vision-contract/`. Long-context image serving, image MTP,
image-aware cross-request prefix reuse and artificial host-pressure stress are
not qualified by this run.
