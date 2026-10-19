"""OpenAI-shaped text HTTP adapter around the bounded scheduler.

Initial capability: greedy text chat/completion, JSON or SSE. Unsupported
sampling, tools, reasoning and stop-string options are rejected explicitly.
"""

import asyncio
import json
import time
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
from ds41_scheduler import QueueFull


class CompletionStream(StreamingResponse):
    def __init__(self, generation, request):
        super().__init__(
            generation,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self.generation_request = request

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.generation_request.cancel()


def create_app(scheduler, codec, *, model_id="ds41-adaptive", max_body_bytes=1 << 20):
    def error(message, status=400):
        return JSONResponse(
            {
                "error": {
                    "message": message,
                    "type": (
                        "invalid_request_error" if status == 400 else "server_error"
                    ),
                }
            },
            status_code=status,
        )

    async def health(request):
        return JSONResponse({"status": "alive"})

    async def ready(request):
        try:
            scheduler.wait_ready(0)
        except (RuntimeError, TimeoutError):
            return error("model not ready", 503)
        if scheduler.stopped.is_set():
            return error("model worker stopped", 503)
        stats = scheduler.stats()
        if stats["stopping"]:
            return error("model worker stopping", 503)
        decision = (stats.get("backend") or {}).get("decision")
        if decision is not None and not decision.get("allow_admission", False):
            return error(
                "request admission paused: " + decision.get("reason", "unavailable"),
                503,
            )
        return JSONResponse({"status": "ready"})

    async def metrics(request):
        return JSONResponse(scheduler.stats())

    async def models(request):
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "local",
                    }
                ],
            }
        )

    async def completion(http_request):
        response = await ready(http_request)
        if response.status_code != 200:
            return response
        try:
            body = bytearray()
            async for chunk in http_request.stream():
                body.extend(chunk)
                if len(body) > max_body_bytes:
                    return error("request body too large", 413)
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("request must be a JSON object")
            chat = http_request.url.path.endswith("/chat/completions")
            allowed = {
                "model",
                "stream",
                "stream_options",
                "max_tokens",
                "max_completion_tokens",
                "temperature",
                "top_p",
                "n",
                "messages" if chat else "prompt",
            }
            unknown = set(data) - allowed
            if unknown:
                raise ValueError("unsupported options: " + ", ".join(sorted(unknown)))
            if data.get("model") != model_id:
                raise ValueError("unknown model")
            if (
                type(data.get("temperature", 0)) not in (int, float)
                or type(data.get("top_p", 1)) not in (int, float)
                or type(data.get("n", 1)) is not int
                or data.get("temperature", 0) != 0
                or data.get("top_p", 1) != 1
                or data.get("n", 1) != 1
            ):
                raise ValueError(
                    "initial backend supports temperature=0, top_p=1 and n=1 only"
                )
            stream = data.get("stream", False)
            if type(stream) is not bool:
                raise ValueError("stream must be boolean")
            stream_options = data.get("stream_options", {})
            if (
                not isinstance(stream_options, dict)
                or set(stream_options) - {"include_usage"}
                or type(stream_options.get("include_usage", False)) is not bool
            ):
                raise ValueError("invalid stream_options")
            if "max_tokens" in data and "max_completion_tokens" in data:
                raise ValueError("specify only one output token limit")
            count = data.get("max_tokens", data.get("max_completion_tokens", 128))
            if type(count) is not int or count < 1:
                raise ValueError("output token limit must be a positive integer")
            prompt = (
                codec.chat_prompt(data.get("messages")) if chat else data.get("prompt")
            )
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("nonempty string prompt required")
            # Validate context before streaming headers; backend revalidates on admission.
            codec.validate(prompt, count)
            request = scheduler.submit(prompt, max_tokens=count)
        except QueueFull as exc:
            return error(str(exc), 429)
        except (ValueError, TypeError, UnicodeError) as exc:
            return error(str(exc))
        except RuntimeError as exc:
            return error(str(exc), 503)
        created = int(time.time())
        ids = []
        emitted = ""

        def usage():
            return {
                "prompt_tokens": request.prompt_tokens or 0,
                "completion_tokens": request.generated,
                "total_tokens": (request.prompt_tokens or 0) + request.generated,
            }

        def choice(text, reason=None, initial=False):
            value = {"index": 0, "finish_reason": reason}
            if chat:
                value["delta"] = (
                    {"role": "assistant", "content": text}
                    if initial
                    else {"content": text}
                )
            else:
                value["text"] = text
            return {
                "id": request.id,
                "object": "chat.completion.chunk" if chat else "text_completion",
                "created": created,
                "model": model_id,
                "choices": [value],
            }

        def sse(value):
            return "data: " + json.dumps(value, ensure_ascii=False) + "\n\n"

        async def events():
            nonlocal emitted
            try:
                yield sse(choice("", initial=True))
                keepalive = time.monotonic()
                while True:
                    try:
                        event = request.read(0)
                    except StopIteration:
                        break
                    if event is None:
                        if time.monotonic() - keepalive > 10:
                            yield ": keepalive\n\n"
                            keepalive = time.monotonic()
                        await asyncio.sleep(0.005)
                        continue
                    ids.append(event.token_id)
                    text = codec.decode(ids)
                    # A byte-level token can end in an incomplete UTF-8 sequence.
                    stable = text.rstrip("\ufffd")
                    if not stable.startswith(emitted):
                        raise RuntimeError("tokenizer revised emitted text")
                    delta = stable[len(emitted) :]
                    emitted = stable
                    if delta:
                        yield sse(choice(delta))
                terminal = request.terminal
                if terminal.reason not in ("stop", "length"):
                    yield sse(
                        {
                            "error": {
                                "message": terminal.error or terminal.reason,
                                "type": "server_error",
                            }
                        }
                    )
                else:
                    text = codec.decode(ids)
                    if not text.startswith(emitted):
                        raise RuntimeError("tokenizer revised emitted text")
                    if text[len(emitted) :]:
                        yield sse(choice(text[len(emitted) :]))
                    yield sse(choice("", terminal.reason))
                    if stream_options.get("include_usage"):
                        value = choice("")
                        value["choices"] = []
                        value["usage"] = usage()
                        yield sse(value)
                yield "data: [DONE]\n\n"
            finally:
                request.cancel()

        if stream:
            return CompletionStream(events(), request)
        try:
            while True:
                if await http_request.is_disconnected():
                    request.cancel()
                    return error("client disconnected", 499)
                try:
                    event = request.read(0)
                except StopIteration:
                    break
                if event is not None:
                    ids.append(event.token_id)
                else:
                    await asyncio.sleep(0.005)
            if request.terminal.reason not in ("stop", "length"):
                return error(
                    request.terminal.error or request.terminal.reason,
                    request.terminal.status_code,
                )
            choice_value = {"index": 0, "finish_reason": request.terminal.reason}
            text = codec.decode(ids)
            if chat:
                choice_value["message"] = {"role": "assistant", "content": text}
            else:
                choice_value["text"] = text
            return JSONResponse(
                {
                    "id": request.id,
                    "object": "chat.completion" if chat else "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [choice_value],
                    "usage": usage(),
                }
            )
        finally:
            request.cancel()

    return Starlette(
        routes=[
            Route("/health", health),
            Route("/ready", ready),
            Route("/v1/models", models),
            Route("/metrics", metrics),
            Route("/v1/completions", completion, methods=["POST"]),
            Route("/v1/chat/completions", completion, methods=["POST"]),
        ]
    )
