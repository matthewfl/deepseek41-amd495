"""HTTP/SSE protocol tests with real scheduler and deterministic fake backend."""

import asyncio
import json
import unittest
from starlette.testclient import TestClient
from ds41_http import create_app, CompletionStream
from ds41_scheduler import Scheduler
from test_scheduler import FakeBackend


class Codec:
    def chat_prompt(self, messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError("bad messages")
        return messages[0]["content"]

    def validate(self, prompt, count):
        if len(prompt) + count > 200:
            raise ValueError("context exceeded")

    def decode(self, ids):
        return "x" * len(ids)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = Scheduler(FakeBackend, capacity=2, output_buffer=2)
        self.scheduler.wait_ready(3)
        self.client = TestClient(
            create_app(self.scheduler, Codec(), max_body_bytes=1024)
        )

    def tearDown(self):
        self.client.close()
        self.scheduler.close(3)

    def body(self, **options):
        return dict(model="ds41-adaptive", prompt="a", max_tokens=3, **options)

    def test_json_completion_and_chat(self):
        r = self.client.post("/v1/completions", json=self.body())
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["choices"][0]["text"], "xxx")
        self.assertEqual(
            data["usage"], dict(prompt_tokens=1, completion_tokens=3, total_tokens=4)
        )
        r = self.client.post(
            "/v1/chat/completions",
            json=dict(
                model="ds41-adaptive",
                messages=[dict(role="user", content="a")],
                max_completion_tokens=2,
            ),
        )
        self.assertEqual(
            r.json()["choices"][0]["message"], dict(role="assistant", content="xx")
        )

    def test_ready_reflects_admission_pause(self):
        with self.scheduler._condition:
            self.scheduler._backend_metrics = dict(
                decision=dict(allow_admission=False, reason="recovery_hold")
            )
        response = self.client.get("/ready")
        self.assertEqual(response.status_code, 503)
        self.assertIn("recovery_hold", response.json()["error"]["message"])
        with self.scheduler._condition:
            self.scheduler._backend_metrics = dict(
                decision=dict(allow_admission=True, reason="quiet")
            )
        self.assertEqual(self.client.get("/ready").status_code, 200)

    def test_sse_usage_and_done(self):
        r = self.client.post(
            "/v1/completions",
            json=self.body(stream=True, stream_options=dict(include_usage=True)),
        )
        self.assertEqual(r.status_code, 200)
        values = [s[6:] for s in r.text.split("\n\n") if s.startswith("data: ")]
        self.assertEqual(values[-1], "[DONE]")
        chunks = [json.loads(v) for v in values[:-1]]
        text = "".join(c["choices"][0]["text"] for c in chunks if c["choices"])
        self.assertEqual(text, "xxx")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "length")

    def test_validation_and_health(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/ready").status_code, 200)
        self.assertEqual(
            self.client.get("/v1/models").json()["data"][0]["id"], "ds41-adaptive"
        )
        for change in [
            dict(model="bad"),
            dict(temperature=1),
            dict(temperature=False),
            dict(top_p=True),
            dict(n=True),
            dict(top_p=0.8),
            dict(n=2),
            dict(stream="yes"),
            dict(tools=[]),
            dict(max_tokens=True),
            dict(max_tokens=300),
            dict(stop=["x"]),
            dict(stream_options={"bogus": True}),
        ]:
            body = self.body()
            body.update(change)
            response = self.client.post("/v1/completions", json=body)
            self.assertEqual(response.status_code, 400, (change, response.text))
        self.assertEqual(
            self.client.post("/v1/completions", content="broken").status_code, 400
        )
        self.assertEqual(
            self.client.post("/v1/completions", content=" " * 1025).status_code, 413
        )

    def test_queue_full(self):
        pending = [self.scheduler.submit("a", max_tokens=100) for _ in range(2)]
        try:
            r = self.client.post("/v1/completions", json=self.body())
            self.assertEqual(r.status_code, 429, r.text)
        finally:
            for request in pending:
                request.cancel()

    def test_stream_transport_failure_cancels(self):
        request = self.scheduler.submit("a", max_tokens=100)

        async def chunks():
            yield "data: {}\n\n"

        response = CompletionStream(chunks(), request)

        async def send(message):
            raise OSError("disconnected")

        async def receive():
            return {"type": "http.disconnect"}

        async def run():
            try:
                await response(
                    {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send
                )
            except Exception:
                pass

        asyncio.run(run())
        self.assertTrue(request.cancelled.is_set())
        self.assertTrue(request.done.wait(3))

    def test_split_unicode_stream(self):
        class SplitCodec(Codec):
            def decode(self, ids):
                return {1: "\ufffd", 2: "€", 3: "€a"}.get(len(ids), "")

        with TestClient(create_app(self.scheduler, SplitCodec())) as client:
            response = client.post("/v1/completions", json=self.body(stream=True))
            chunks = [
                json.loads(part[6:])
                for part in response.text.split("\n\n")
                if part.startswith("data: ") and part != "data: [DONE]"
            ]
            text = "".join(chunk["choices"][0]["text"] for chunk in chunks)
            self.assertEqual(text, "€a")

    def test_pressure_admission_returns_503(self):
        class Busy(RuntimeError):
            status_code = 503

        class Backend(FakeBackend):
            def begin(self, prompt, max_tokens):
                raise Busy("memory pressure")

        scheduler = Scheduler(Backend)
        try:
            scheduler.wait_ready(3)
            with TestClient(create_app(scheduler, Codec())) as client:
                response = client.post("/v1/completions", json=self.body())
                self.assertEqual(response.status_code, 503)
                self.assertEqual(scheduler.stats()["admitted"], 0)
        finally:
            scheduler.close(3)

    def test_runtime_error_json_and_stream(self):
        body = self.body()
        body["prompt"] = "fail"
        r = self.client.post("/v1/completions", json=body)
        self.assertEqual(r.status_code, 500, r.text)
        body["stream"] = True
        r = self.client.post("/v1/completions", json=body)
        self.assertIn("kernel failure", r.text)
        self.assertIn("[DONE]", r.text)


if __name__ == "__main__":
    unittest.main()
