# Image inputs

Vision work resumed on 10 November 2026. This page tracks implementation and qualification; image serving is not yet claimed complete.

The public launcher prepares a separate BF16 vision artifact from the same official checkpoint used for language weights. `model.vision = true` enables the capability (the current default); `false` disables it. No separate model download is needed when the full official checkpoint is present. The encoder, aligner and markers contain 485268480 parameters and 970536960 weight bytes.

Startup validates the artifact without loading encoder weights onto the GPU. The first image request loads them through the adaptive memory-owner gate. Requests retain their encoded image rows independently; encoder scratch is released after encoding. Weights are eligible for unloading after 60 seconds without image encoding, or severe host memory pressure. Same-device image profiles admit an additional conservative 3 GiB in the mandatory workspace plan; this is capacity/headroom, not 3 GiB permanently allocated. Actual encoder weights and graph buffers use that bank's physical tickets. This headroom can select a smaller prefill tier and reduce the budget available for optional expert upgrades. A later image request reloads them. Metrics under `backend.vision` report loads, unloads, resident weight bytes and retained backend workspace. Encoder unloading does not invalidate existing sequence KV.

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
}
request = urllib.request.Request(
    "http://127.0.0.1:8142/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=180) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

Use `data:image/jpeg;base64,` for JPEG data. Several image parts can appear in one message. Encoder loading and encoding share the serialized execution owner to bound memory and make retirement safe. A new image may delay another active request while its encoder pass runs; this is not a claim of background concurrent encoding.

V4.1 language attention stays causal on image rows. Image markers and projected patch rows select the model's image-specific expert-routing bias, do not contribute to Engram n-grams, and must receive no Engram residual. The encoder transformer has its own image attention, separate from these language-model rules.

## Qualification in progress

Small reference checks cover 109 image layouts, seven complete RGB/BF16 preprocessing cases and a medium-image encoder comparison against the official BF16 reference (final embedding NMSE approximately 1.30e-5). The medium encoder took approximately 0.95 seconds; the maximum 1024-image-token case took 18.59 seconds and used approximately 1.68 GB scratch. Those are component timings, not HTTP request latency.

The initial full-server screen uses two slots and 73728 context capacity. The four-slot 401408-context image memory envelope remains unresolved and must not be advertised as qualified. The screen command is:

```sh
.venv/bin/python tools/qualify_vision.py --url http://127.0.0.1:8142 --output /tmp/vision-results.json
```

It exercises image colors, multiple images, OCR, text regression and idle unload/reload. Full model HTTP results, concurrency and cancellation qualification are pending.
