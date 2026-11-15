# Image inputs

V4.1 image input is implemented and HTTP-tested on 10 November 2026. The qualified configuration uses two slots, 73728-token context capacity and the same adaptive expert precisions as the text runtime. Image-bearing requests decode autoregressively; ordinary text retains MTP.

The public launcher prepares a separate BF16 vision artifact from the same official checkpoint used for language weights. `model.vision = true` enables the capability (the current default); `false` disables it. No separate model download is needed when the full official checkpoint is present. The encoder, aligner and markers contain 485268480 parameters and 970536960 weight bytes.

Startup validates the artifact without loading encoder weights onto the GPU. The first image request loads them through the adaptive memory-owner gate. Requests retain their encoded image rows independently; encoder scratch is released after encoding. Weights are eligible for unloading after 60 seconds without image encoding, or severe host memory pressure. Text startup reserves zero encoder memory. On the first image request, same-device image admission must fund an additional conservative 3 GiB in the mandatory workspace plan before loading the encoder. The allowance is retained while encoder owners are live and released after unloading; it is not an upfront text-serving reservation. Text and image prefill receipts also distinguish their graph arenas and host staging while keeping vision descriptors bound. Actual encoder weights and graph buffers use that bank's physical tickets. This headroom can select a smaller prefill tier and reduce the budget available for optional expert upgrades. A later image request reloads them. Metrics under `backend.vision` report loads, unloads, resident weight bytes and retained backend workspace. Encoder unloading does not invalidate existing sequence KV.

The HTTP interface uses `/v1/chat/completions`, with user content parts of type `text` and `image_url`. Initially use inline PNG/JPEG data URLs. Image-bearing requests use autoregressive decoding; text requests can still use MTP. Token-only prefix-cache export is disabled for image prefixes until image identity is represented safely.

## Sending an image

Use the ordinary manual launcher with `model.vision = true` in the TOML config:

```sh
scripts/serve.sh
```

For example, send a local PNG without installing a client library:

```python
import base64, json, urllib.request
from pathlib import Path
image = Path("picture.png")
url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
body = {
    "model": "ds41",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this picture."},
        {"type": "image_url", "image_url": {"url": url}},
    ]}],
    "max_tokens": 128,
    "temperature": 0,
    "reasoning_effort": "none",
}
request = urllib.request.Request(
    "http://127.0.0.1:8142/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=180) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

Use `data:image/jpeg;base64,` for JPEG data. Several image parts can appear in one message. Encoder loading and encoding share the serialized execution owner to bound memory and make retirement safe. A new image may delay another active request while its encoder pass runs; this is not a claim of background concurrent encoding.

V4.1 language attention stays causal on image rows. Image markers and projected patch rows select the model's image-specific expert-routing bias, do not contribute to Engram n-grams, and must receive no Engram residual. The encoder transformer has its own image attention, separate from these language-model rules.

## Measured results

Small reference checks cover 109 image layouts, seven complete RGB/BF16 preprocessing cases and a medium-image encoder comparison against the official BF16 reference (final embedding NMSE approximately 1.30e-5). The medium encoder took approximately 0.95 seconds; the maximum 1024-image-token case took 18.59 seconds and used approximately 1.68 GB scratch. Those are component timings, not HTTP request latency.

The full-server screen passed transport, image-dependent answers and encoder lifecycle checks. These are small functional/latency tests, not a general vision benchmark or a 73728-token image-context throughput test. The server was built at `eaa7e48c`; [raw receipts and reproduction details](evidence/vision-http-2026-11-10/README.md) retain configuration, hashes, usage and memory metrics.

| Check | Observed result |
| --- | --- |
| Red, blue and green circles; identical question | All correct; 3.19–3.84 s per request |
| Ordered pair of images | Correct “red, blue”; 5.20 s |
| Natural photograph | Correct “Two cats … two remote controls”; 4.81 s |
| Standard-font OCR | Correct “HELLO 123”; 3.77 s |
| JPEG circle | Correct; 3.22 s |
| Image in conversation history | Correct shape; 3.36 s |
| Two concurrent image requests | Both correct; 4.42 and 6.52 s client wall time |
| Streamed 46-token description | 3.20 s client time to first content; 6.70 s total; 13.1 tokens/s server decode metric |
| Invalid image, then valid request | HTTP 400, followed by a correct answer |
| Client disconnect after first image output | Subsequent text request answered correctly in 1.58 s |
| Text regression after images | Correct “5”; 1.53 s |

The crude hand-drawn `K7` probe returned `h<`, a recorded failure. The standard-font test and photo passed, but this screen does not certify OCR accuracy or general model quality. The existing compact expert baseline remains approximate.

Startup reported zero encoder weight bytes and zero loads. After image requests it reported 970536960 bytes and one load; after 65 idle seconds, zero weight bytes and one unload; after another image, the weight bytes returned and loads increased to two. Backend-owned Lt workspace remained 79691776 bytes through unload: weights and encoder graph scratch retire, not every byte of the shared backend. Baseline demand loads/waits, missing expert groups and process swap remained zero at the captured lifecycle boundaries and after extended tests.

The memory plan admits a 3 GiB encoder allowance with enforced 1 GiB weight and 2 GiB scratch ceilings. A 1280-row fallback for the two-slot image profile reduces mandatory prefill workspace by 2.293 GiB compared with 2048 rows. Earlier conservative reservations caused baseline eviction/reload cycles and minute-long requests; those runs are rejected as performance results. The successful configuration preserves context and numerical precision.

Reproduce the basic screen on a freshly started server (it expects an initially unloaded encoder):

```sh
.venv/bin/python tools/qualify_vision.py --url http://127.0.0.1:8142 --output /tmp/vision-results.json
```

Then run the concurrent/streaming/history screen:

```sh
.venv/bin/python tools/qualify_vision_extended.py --output /tmp/vision-extra.json
```

Add `--jpeg-fixture /path/to/red-circle.jpg` for the optional JPEG color case. The receipts describe the additional photo, OCR and disconnect tests.

## Current limits

- The qualified image profile is same-GPU, two slots and 73728 context capacity. Four-slot 401408-context image serving, separate encoder devices and long-context image throughput are not qualified.
- Image encoding is serialized with the inference execution owner. Concurrent requests work, but encoder passes do not run simultaneously with another request's GPU inference.
- Image-bearing requests use AR rather than MTP. Image-aware MTP needs a separate draft-feature contract and quality qualification.
- Each image is limited by the official preprocessing contract to 1024 image-block tokens. The 18.59-second maximum-grid measurement above is a standalone component stress test; full HTTP maximum-grid latency was not measured.
- Continued requests carrying image history recompute the image prefix. The current sequence keeps its KV, but token-only cross-request prefix reuse is intentionally disabled for image prefixes until image identity is represented in the cache key.
- Cancellation is observed between bounded encoder operations; it cannot interrupt a single in-flight encoder graph. Disconnect after first output and subsequent request recovery were tested. Severe-pressure encoder retirement is implemented but was not tested by deliberately exhausting host memory.

The local manual launch configuration now selects this two-slot image profile. The previous four-slot/400K configuration is preserved at `~/.cache/ds41-runs/v41-vision-http-v1/pre-vision-local.toml`. An optional [user service](systemd.md) now wraps this configuration; automatic startup remains disabled.
