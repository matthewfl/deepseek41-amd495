"""CPU request-state ownership/admission checks; no model load needed."""

import unittest
import torch
from ds41_contexts import ContextBank


class ContextTests(unittest.TestCase):
    def test_isolation_and_admission(self):
        module = torch.nn.Module()
        module.register_buffer("cache", torch.zeros(2, 4))
        module.register_buffer("weight", torch.ones(8))
        original_weight = module.weight
        bank = ContextBank([(module, "cache", module.cache.clone())], budget=64)
        original_request = bank.contexts[0].request_id
        module.cache.fill_(3)
        other = bank.create()
        self.assertNotEqual(bank.contexts[other].request_id, original_request)
        with self.assertRaises(MemoryError):
            bank.create()
        bank.contexts[0].position = 5
        bank.activate(other)
        self.assertEqual(module.cache.sum().item(), 0)
        module.cache.fill_(7)
        bank.contexts[other].position = 9
        bank.activate(0)
        self.assertEqual(module.cache.sum().item(), 24)
        self.assertEqual(bank.contexts[0].position, 5)
        self.assertIs(module.weight, original_weight)
        self.assertEqual(bank.contexts[0].request_id, original_request)
        bank.reset()
        self.assertNotEqual(bank.contexts[0].request_id, original_request)
        self.assertEqual(module.cache.sum().item(), 0)
        self.assertEqual(bank.contexts[0].position, 0)
        bank.activate(other)
        self.assertEqual(module.cache.sum().item(), 56)
        with self.assertRaises(RuntimeError):
            bank.release(other)
        with self.assertRaises(ValueError):
            bank.release(0)
        bank.activate(0)
        bank.release(other)
        with self.assertRaises(KeyError):
            bank.activate(other)
        self.assertEqual(len(bank.contexts), 1)
        bank.create()


if __name__ == "__main__":
    unittest.main()
