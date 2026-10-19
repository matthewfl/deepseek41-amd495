"""Dependency coverage plus exact model/cache equality on an integer toy graph."""

import unittest
from ds41_prefill_plan import suffix_plan


class PrefillPlanTests(unittest.TestCase):
    def test_dependency_coverage(self):
        for length in (
            1,
            17,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            257,
            1024,
            8192,
            65536,
            65553,
        ):
            for layers in (3, 8, 40):
                for window in (1, 3, 128):
                    for alignment in (1, 16, 64):
                        source = layers // 2
                        plan = suffix_plan(
                            length, layers, window, (0, source), alignment=alignment
                        )
                        for p in plan:
                            self.assertLessEqual(p.input_first, p.raw_kv_first)
                            self.assertLessEqual(p.raw_kv_first, p.query_first)
                            self.assertLess(p.query_first, p.end)
                            if p.layer <= source:
                                self.assertEqual(p.query_first, 0)
                        self.assertLessEqual(
                            plan[-1].query_first, max(0, length - window)
                        )

    def test_full_graph_and_decode_ring_equal(self):
        for length in (1, 7, 17, 63, 64, 65, 129, 257):
            for window in (1, 3, 7):
                layers, source = 8, 3
                plan = suffix_plan(length, layers, window, (1, source), alignment=4)

                def execute(pruned):
                    h = {i: (i * i + 3 * i + 17) % 1009 for i in range(length)}
                    caches = []
                    global_kv = None
                    for layer in range(layers):
                        if layer in (1, source):
                            global_kv = h.copy()
                        query_first = plan[layer].query_first if pruned else 0
                        raw_first = plan[layer].raw_kv_first if pruned else 0
                        raw = {i: h[i] for i in range(raw_first, length)}
                        caches.append(
                            tuple(
                                raw[i] for i in range(max(0, length - window), length)
                            )
                        )
                        out = {}
                        for pos in range(query_first, length):
                            local = sum(
                                raw[i] for i in range(max(0, pos - window + 1), pos + 1)
                            )
                            global_sum = (
                                sum(global_kv[i] for i in range(pos + 1))
                                if global_kv
                                else 0
                            )
                            out[pos] = (
                                local + global_sum * 3 + raw[pos] * 7 + layer
                            ) % 1009
                        h = out
                    return h, caches

                full, full_cache = execute(False)
                pruned, pruned_cache = execute(True)
                self.assertEqual(pruned, {i: full[i] for i in pruned})
                self.assertEqual(pruned_cache, full_cache)

    def test_invalid(self):
        for args in (
            (0, 40, 128, (20,)),
            (10, 0, 128, (0,)),
            (10, 4, 0, (0,)),
            (10, 4, 3, ()),
            (10, 4, 3, (4,)),
        ):
            with self.assertRaises(ValueError):
                suffix_plan(*args)


if __name__ == "__main__":
    unittest.main()
