"""Standard OpenAI client against an explicitly launched local native server."""

import concurrent.futures
import json
import time
import httpx
from openai import OpenAI

base = "http://127.0.0.1:18041"
deadline = time.monotonic() + 600
while True:
    try:
        if httpx.get(base + "/ready").status_code == 200:
            break
    except httpx.TransportError:
        pass
    if time.monotonic() > deadline:
        raise TimeoutError("server did not become ready")
    time.sleep(0.25)
client = OpenAI(base_url=base + "/v1", api_key="local", timeout=120, max_retries=0)
assert client.models.list().data[0].id == "ds41-adaptive"
plain = client.completions.create(
    model="ds41-adaptive",
    prompt="The capital of France is",
    max_tokens=3,
    temperature=0,
)
assert plain.choices[0].text == " Paris.", plain
stream = client.completions.create(
    model="ds41-adaptive",
    prompt="The capital of Japan is",
    max_tokens=3,
    temperature=0,
    stream=True,
    stream_options={"include_usage": True},
)
chunks = list(stream)
text = "".join(c.choices[0].text for c in chunks if c.choices)
assert text == " Tokyo.", text
assert chunks[-1].usage.completion_tokens == 3
chat = client.chat.completions.create(
    model="ds41-adaptive",
    messages=[{"role": "user", "content": "Reply with exactly OK."}],
    max_tokens=4,
    temperature=0,
)
assert chat.choices[0].message.role == "assistant"
assert chat.choices[0].message.content


# Concurrent requests share the owner while preserving request state.
def run(prompt):
    return (
        client.completions.create(
            model="ds41-adaptive", prompt=prompt, max_tokens=2, temperature=0
        )
        .choices[0]
        .text
    )


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    simultaneous = list(
        pool.map(run, ["The capital of France is", "The capital of Japan is"])
    )
assert simultaneous == [" Paris.", " Tokyo."], simultaneous
cancelled_before = httpx.get(base + "/metrics").json()["finished"].get("cancelled", 0)
with client.completions.create(
    model="ds41-adaptive",
    prompt="Write an extended story about a journey.",
    max_tokens=64,
    temperature=0,
    stream=True,
) as stream:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].text:
            break
# A disconnected HTTP stream must retire its GPU context after current work.
for _ in range(240):
    stats = httpx.get(base + "/metrics").json()
    if (
        stats["admitted"] == 0
        and stats["finished"].get("cancelled", 0) > cancelled_before
    ):
        break
    time.sleep(0.25)
else:
    raise AssertionError(("HTTP disconnect did not retire request", stats))
print(
    json.dumps(
        dict(
            status="PASS",
            completion=plain.choices[0].text,
            streamed_completion=text,
            chat_content=chat.choices[0].message.content,
            simultaneous_completions=simultaneous,
            usage=plain.usage.model_dump(),
            scheduler=stats,
            scope="Real localhost native target with standard OpenAI client; JSON/SSE text/chat, concurrent requests and disconnect cancellation. Not quality, TPS, MTP or mixed-tier acceptance.",
        ),
        indent=2,
    )
)
