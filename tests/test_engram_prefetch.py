"""Bounded raw prefetch lifecycle and exact foreground decoder on CPU fixtures."""

from concurrent.futures import ThreadPoolExecutor
import threading
import unittest
import torch
from ds41_checkpoint import DiskEngramEmbedding
from ds41_engram_prefetch import PreparedEngramRows


class Rows:
    def __init__(self, value):
        self.value = value

    def tensor(self, *, device):
        return self.value.to(device)


class DiskFixture:
    def disk(self, reader=None):
        disk = DiskEngramEmbedding.__new__(DiskEngramEmbedding)
        torch.nn.Module.__init__(disk)
        disk.batched_rows = True
        disk.num_embeddings, disk.dim, disk.max_indices = 16, 32, 100
        disk._lock = threading.Lock()
        disk._closed = False
        disk._prepared = set()
        disk._bound_prepared = None
        disk._admission = threading.BoundedSemaphore(1)
        disk._pool = ThreadPoolExecutor(max_workers=1)
        disk.calls = []

        def read(rows):
            disk.calls.append(list(rows))
            return (
                Rows(
                    torch.tensor(rows, dtype=torch.float32)[:, None]
                    .expand(-1, 32)
                    .to(torch.float8_e4m3fn)
                ),
                Rows(torch.full((len(rows), 1), 127, dtype=torch.uint8)),
            )

        disk._read_batched = read if reader is None else reader
        self.addCleanup(disk.close)
        return disk


class EngramPrefetchTests(DiskFixture, unittest.TestCase):
    def test_prefetch_exact_duplicates_masks_and_release(self):
        disk = self.disk()
        ids = torch.tensor([[1, 2, 2, -1, 17]])
        reference = disk(ids)
        expected = torch.tensor([[1, 2, 2, 0, 0]], dtype=torch.bfloat16)[
            ..., None
        ].expand(-1, -1, 32)
        self.assertTrue(torch.equal(reference, expected))
        with disk.prepare(ids, max_bytes=2 << 20) as job:
            with disk.bind_prepared(job):
                actual = disk(ids)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(disk.calls, [[1, 2], [1, 2]])
        self.assertTrue(job.closed)
        self.assertEqual(job.parts, [])
        self.assertIsNone(job.future)
        self.assertEqual(disk._prepared, set())
        self.assertTrue(disk._admission.acquire(blocking=False))
        disk._admission.release()

    def test_byte_denial_does_not_start_read_or_pin_permit(self):
        disk = self.disk()
        self.assertIsNone(disk.prepare(torch.tensor([[1]]), max_bytes=0))
        self.assertEqual(disk.calls, [])
        self.assertTrue(disk._admission.acquire(blocking=False))
        disk._admission.release()

    def test_owned_ids_reject_mutation_and_wrong_binding(self):
        disk = self.disk()
        ids = torch.tensor([[1, 2]])
        with disk.prepare(ids, max_bytes=2 << 20) as job:
            ids[0, 0] = 3
            with disk.bind_prepared(job):
                with self.assertRaisesRegex(ValueError, "IDs differ"):
                    disk(ids)
                with self.assertRaisesRegex(RuntimeError, "bound"):
                    with disk.bind_prepared(job):
                        pass

    def test_read_failure_propagates_and_releases(self):
        def broken(rows):
            raise RuntimeError("source fingerprint mismatch")

        disk = self.disk(broken)
        ids = torch.tensor([[1]])
        job = disk.prepare(ids, max_bytes=2 << 20)
        with disk.bind_prepared(job):
            with self.assertRaisesRegex(RuntimeError, "fingerprint"):
                disk(ids)
        self.assertTrue(job.closed)
        self.assertTrue(disk._admission.acquire(blocking=False))
        disk._admission.release()

    def test_prepared_invalid_scale_is_rejected_by_the_unchanged_decoder(self):
        def invalid(rows):
            return Rows(torch.zeros(len(rows), 32).to(torch.float8_e4m3fn)), Rows(
                torch.full((len(rows), 1), 255, dtype=torch.uint8)
            )

        disk = self.disk(invalid)
        ids = torch.tensor([[1]])
        job = disk.prepare(ids, max_bytes=2 << 20)
        with disk.bind_prepared(job):
            with self.assertRaisesRegex(ValueError, "scale code"):
                disk(ids)
        self.assertTrue(job.closed)
        self.assertEqual(disk._prepared, set())

    def test_close_drains_active_read_and_blocks_new_lookups(self):
        started, release, done = threading.Event(), threading.Event(), threading.Event()

        def blocked(rows):
            started.set()
            if not release.wait(3):
                raise RuntimeError("test read was not released")
            return Rows(torch.zeros(len(rows), 32).to(torch.float8_e4m3fn)), Rows(
                torch.full((len(rows), 1), 127, dtype=torch.uint8)
            )

        disk = self.disk(blocked)
        job = disk.prepare(torch.tensor([[1]]), max_bytes=2 << 20)
        self.assertTrue(started.wait(1))

        def closer():
            disk.close()
            done.set()

        thread = threading.Thread(target=closer)
        thread.start()
        self.assertFalse(done.is_set())
        release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(job.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            disk(torch.tensor([[-1]]))

    def test_close_and_nested_borrow_cannot_release_active_owner(self):
        disk = self.disk()
        with disk.prepare(torch.tensor([[1]]), max_bytes=2 << 20) as job:
            with job.borrow():
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    with job.borrow():
                        pass
                with self.assertRaisesRegex(RuntimeError, "finish consuming"):
                    job.close()

    def test_interrupted_close_still_drains_before_releasing(self):
        disk = self.disk()

        class Future:
            calls = 0

            def cancel(self):
                return False

            def done(self):
                return self.calls > 1

            def result(self):
                self.calls += 1
                if self.calls == 1:
                    raise TimeoutError("inference alarm")

        self.assertTrue(disk._admission.acquire(blocking=False))
        job = PreparedEngramRows(disk, torch.tensor([[1]]), [1], 100)
        disk._prepared.add(job)
        job.future = Future()
        with self.assertRaisesRegex(TimeoutError, "inference alarm"):
            job.close()
        self.assertTrue(job.closed)
        self.assertEqual(disk._prepared, set())
        self.assertTrue(disk._admission.acquire(blocking=False))
        disk._admission.release()


class EngramScopeTests(DiskFixture, unittest.TestCase):
    def coordinator(self, *, budget=4 << 20, min_tokens=2):
        from types import SimpleNamespace
        from ds41_engram_prefetch import EngramPrefetch

        class Hash(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layout = SimpleNamespace(layer_ids=(1, 14))

            def forward(self, ids):
                return torch.stack((ids, ids + 1), dim=2).unsqueeze(-1)

        hasher = Hash()
        disks = {1: self.disk(), 14: self.disk()}
        coordinator = EngramPrefetch(
            hasher, disks, budget=budget, min_tokens=min_tokens
        )
        self.addCleanup(coordinator.close)
        return hasher, disks, coordinator

    def test_scoped_hash_hook_matches_two_requests_and_releases_every_owner(self):
        hasher, disks, coordinator = self.coordinator()
        for ids in (torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])):
            with coordinator.scope(0, 3):
                hashes = hasher(ids)
                for i, layer in enumerate((1, 14)):
                    result = disks[layer](hashes[:, :, i, :])
                    expected = (
                        (ids + i)
                        .to(torch.bfloat16)[..., None, None]
                        .expand(-1, -1, 1, 32)
                    )
                    self.assertTrue(torch.equal(result, expected))
            self.assertFalse(coordinator.active)
            self.assertEqual(coordinator.stats()["active_charge_bytes"], 0)
            self.assertTrue(
                all(
                    d._bound_prepared is None and not d._prepared
                    for d in disks.values()
                )
            )
            self.assertTrue(all(v["consumed"] == 1 for v in coordinator.last))
        self.assertLessEqual(coordinator.peak_bytes, coordinator.budget)

    def test_byte_denial_nonzero_and_paused_paths_fall_back_normally(self):
        hasher, disks, coordinator = self.coordinator(budget=1)
        ids = torch.tensor([[1, 2, 3]])
        for start in (0, 4):
            with coordinator.scope(start, 3):
                hashes = hasher(ids)
                self.assertIsNone(disks[1]._bound_prepared)
                self.assertEqual(disks[1](hashes[:, :, 0, :]).shape, (1, 3, 1, 32))
        coordinator.set_admission(False, reclaim=True)
        with coordinator.scope(0, 3):
            hasher(ids)
            self.assertEqual(coordinator.jobs, [])
        self.assertEqual(coordinator.denied, 2)

    def test_injected_forward_failure_and_nested_scope_unwind(self):
        hasher, disks, coordinator = self.coordinator()
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with coordinator.scope(0, 3):
                hasher(torch.tensor([[1, 2, 3]]))
                with self.assertRaisesRegex(RuntimeError, "nested"):
                    with coordinator.scope(0, 3):
                        pass
                raise RuntimeError("injected")
        self.assertFalse(coordinator.active)
        self.assertTrue(
            all(d._bound_prepared is None and not d._prepared for d in disks.values())
        )
        coordinator.close()
        self.assertEqual(len(hasher._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
