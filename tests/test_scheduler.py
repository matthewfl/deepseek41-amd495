"""Scheduler resource, fairness, cancellation and backpressure contracts."""

import threading
import time
import unittest
from ds41_scheduler import Scheduler, QueueFull


class FakeBackend:
    def __init__(self):
        self.owner = threading.get_ident()
        self.handles = set()
        self.calls = []
        self.closed = False

    def check(self):
        assert threading.get_ident() == self.owner

    def begin(self, prompt, max_tokens):
        self.check()
        if prompt == "bad":
            raise ValueError("invalid prompt")
        handle = (prompt, len(self.calls), object())
        self.handles.add(handle)
        return handle, len(prompt)

    def step(self, handle):
        self.check()
        self.calls.append(handle[0])
        if handle[0] == "fail":
            raise ValueError("kernel failure")
        return 42, False

    def release(self, handle):
        self.check()
        self.handles.remove(handle)

    def close(self):
        self.check()
        assert not self.handles
        self.closed = True


class SchedulerTests(unittest.TestCase):
    def factory(self):
        self.backend = FakeBackend()
        return self.backend

    def collect(self, request):
        result = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                token = request.read(0.01)
                if token is not None:
                    result.append(token.token_id)
            except StopIteration:
                return result
        self.fail("request did not finish")

    def test_idle_background_yields_without_holding_admission_lock(self):
        entered, resume, submitted = (threading.Event() for _ in range(3))
        modes = []

        class BackgroundBackend(FakeBackend):
            def background(self, *, idle):
                self.check()
                modes.append(idle)
                if idle and not entered.is_set():
                    entered.set()
                    resume.wait(2)

        backend = BackgroundBackend.__new__(BackgroundBackend)

        def factory():
            BackgroundBackend.__init__(backend)
            return backend

        scheduler = Scheduler(factory)
        requests = []

        def submit():
            requests.append(scheduler.submit("request", max_tokens=1))
            submitted.set()

        thread = threading.Thread(target=submit)
        try:
            self.assertTrue(entered.wait(2))
            thread.start()
            self.assertTrue(submitted.wait(1), "idle callback held admission lock")
            resume.set()
            self.assertEqual(self.collect(requests[0]), [42])
            self.assertIn(False, modes)
        finally:
            resume.set()
            if thread.ident is not None:
                thread.join(2)
            scheduler.close(3)

    def test_fairness_and_owner(self):
        gate = threading.Event()

        def factory():
            gate.wait(3)
            return self.factory()

        scheduler = Scheduler(factory, max_active=2)
        try:
            a = scheduler.submit("a", max_tokens=3)
            b = scheduler.submit("b", max_tokens=3)
            gate.set()
            scheduler.wait_ready(3)
            self.assertEqual(self.collect(a), [42] * 3)
            self.assertEqual(self.collect(b), [42] * 3)
            self.assertEqual(self.backend.calls, ["a", "b"] * 3)
            self.assertEqual(a.terminal.reason, "length")
            self.assertEqual(a.terminal.output_tokens, 3)
        finally:
            gate.set()
            scheduler.close(3)
        self.assertTrue(self.backend.closed)

    def test_cancel_queue_and_capacity(self):
        gate = threading.Event()

        def factory():
            gate.wait(3)
            return self.factory()

        scheduler = Scheduler(factory, capacity=2, output_buffer=1)
        try:
            a = scheduler.submit("a", max_tokens=100)
            b = scheduler.submit("b", max_tokens=100)
            with self.assertRaises(QueueFull):
                scheduler.submit("c", max_tokens=1)
            b.cancel()
            gate.set()
            self.assertEqual(self.collect(b), [])
            self.assertEqual(b.terminal.reason, "cancelled")
            a.cancel()
            self.collect(a)
            self.assertNotIn("b", self.backend.calls)
            c = scheduler.submit("c", max_tokens=1)
            self.assertEqual(self.collect(c), [42])
        finally:
            gate.set()
            scheduler.close(3)

    def test_slow_consumer_does_not_block_other_stream(self):
        scheduler = Scheduler(self.factory, output_buffer=1, slow_client_seconds=0.05)
        try:
            scheduler.wait_ready(3)
            slow = scheduler.submit("slow", max_tokens=100)
            fast = scheduler.submit("fast", max_tokens=4)
            self.assertEqual(self.collect(fast), [42] * 4)
            self.assertTrue(slow.done.wait(3))
            self.assertEqual(slow.events.qsize(), 1)
            self.assertEqual(slow.terminal.reason, "slow_consumer")
            self.assertEqual(slow.terminal.output_tokens, 1)
        finally:
            scheduler.close(3)

    def test_request_errors_and_shutdown_cleanup(self):
        scheduler = Scheduler(self.factory, output_buffer=1)
        scheduler.wait_ready(3)
        for prompt in ("bad", "fail"):
            request = scheduler.submit(prompt, max_tokens=2)
            self.assertEqual(self.collect(request), [])
            self.assertEqual(request.terminal.reason, "error")
        pending = scheduler.submit("live", max_tokens=100)
        scheduler.close(3)
        self.assertTrue(pending.done.is_set())
        self.assertEqual(pending.terminal.reason, "cancelled")
        self.assertFalse(self.backend.handles)
        with self.assertRaises(RuntimeError):
            scheduler.submit("late", max_tokens=1)

    def test_maintenance_and_resource_rejection(self):
        class Busy(RuntimeError):
            status_code = 503

        class Backend(FakeBackend):
            def maintenance(self):
                self.check()
                return {"pressure": True}

            def begin(self, prompt, max_tokens):
                self.check()
                raise Busy("admission paused")

        scheduler = Scheduler(Backend)
        try:
            scheduler.wait_ready(3)
            request = scheduler.submit("a", max_tokens=1)
            self.assertEqual(self.collect(request), [])
            self.assertEqual(request.terminal.status_code, 503)
            self.assertEqual(scheduler.stats()["backend"], {"pressure": True})
            self.assertEqual(scheduler.stats()["admitted"], 0)
        finally:
            scheduler.close(3)

    def test_startup_failure(self):
        gate = threading.Event()

        def fail():
            gate.wait(3)
            raise ValueError("model load failed")

        scheduler = Scheduler(fail)
        request = scheduler.submit("a", max_tokens=1)
        gate.set()
        with self.assertRaises(RuntimeError):
            scheduler.wait_ready(3)
        self.assertEqual(self.collect(request), [])
        self.assertEqual(request.terminal.reason, "error")
        scheduler.close(3)


if __name__ == "__main__":
    unittest.main()
