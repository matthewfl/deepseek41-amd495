"""CPU buffer snapshots: isolation, ownership, generation and joint admission."""

import unittest
import torch
from ds41_contexts import ContextBank


class CheckpointTests(unittest.TestCase):
    def setup_bank(self, *, multiplier=4, max_checkpoints=32):
        module = torch.nn.Module()
        slots = []
        for index, name in enumerate(
            (
                "window_kv_cache",
                "compress_kv_cache",
                "k_cache",
                "kv_state",
                "score_state",
                "cache",
            )
        ):
            value = torch.full((2, 4), float(index))
            module.register_buffer(name, value)
            slots.append((module, name, value.clone()))
        module.register_buffer("weight", torch.ones(3))
        size = sum(v.numel() * v.element_size() for _, _, v in slots)
        return module, ContextBank(
            slots, budget=multiplier * size, max_checkpoints=max_checkpoints
        )

    def test_context_high_water_survives_release(self):
        _, bank = self.setup_bank()
        keys = [bank.create(), bank.create()]
        self.assertEqual(bank.stats()["peak_contexts"], 3)
        for key in keys:
            bank.release(key)
        self.assertEqual(bank.stats()["contexts"], 1)
        self.assertEqual(bank.stats()["peak_contexts"], 3)

    def test_restore_every_buffer_and_metadata(self):
        module, bank = self.setup_bank()
        context = bank.contexts[0]
        context.position, context.last_precision_epoch = 5, 7
        context.draft_position = 4
        request = context.request_id
        precision = object()
        handle = bank.save(precision)
        pointers = [value.data_ptr() for value in context.buffers]
        for value in context.buffers:
            value.add_(99)
        context.position, context.failed, context.last_precision_epoch = 9, True, 8
        context.draft_position = 9
        self.assertIs(bank.restore(handle), precision)
        self.assertEqual(
            (context.position, context.failed, context.last_precision_epoch),
            (5, False, 7),
        )
        self.assertEqual(context.request_id, request)
        self.assertEqual(context.draft_position, 4)
        self.assertEqual(pointers, [value.data_ptr() for value in context.buffers])
        for value, (_, _, initial) in zip(context.buffers, bank.slots):
            self.assertTrue(torch.equal(value, initial))
        self.assertEqual(
            bank.stats()["charged_payload_bytes"], 2 * bank.bytes_per_context
        )
        bank.discard(handle)
        self.assertEqual(bank.stats()["checkpoints"], 0)
        with self.assertRaises(KeyError):
            bank.restore(handle)

    def test_joint_context_checkpoint_budget_and_limit(self):
        _, bank = self.setup_bank(multiplier=2)
        handle = bank.save()
        with self.assertRaises(MemoryError):
            bank.create()
        with self.assertRaises(MemoryError):
            bank.save()
        bank.discard(handle)
        other = bank.create()
        bank.release(other)
        _, limited = self.setup_bank(max_checkpoints=1)
        limited.save()
        with self.assertRaises(MemoryError):
            limited.save()

    def test_wrong_context_owner_and_reset_invalidation(self):
        _, bank = self.setup_bank()
        handle = bank.save()
        other = bank.create()
        bank.activate(other)
        with self.assertRaises(ValueError):
            bank.restore(handle)
        bank.activate(0)
        _, foreign = self.setup_bank()
        foreign_handle = foreign.save()
        with self.assertRaises(KeyError):
            bank.restore(foreign_handle)
        bank.reset()
        with self.assertRaises(KeyError):
            bank.restore(handle)
        self.assertEqual(bank.stats()["checkpoints"], 0)
        bank.activate(other)
        bank.save()
        bank.activate(0)
        bank.release(other)
        self.assertEqual(bank.stats()["checkpoints"], 0)


if __name__ == "__main__":
    unittest.main()
