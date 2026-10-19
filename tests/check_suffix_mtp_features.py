"""CPU semantic checks for suffix feature positions and initial draft-tail admission.

These tests exercise actual suffix control/seed methods on small deterministic
models. They do not qualify released-model attention, MTP quality or throughput.
"""

import threading
from types import SimpleNamespace
import unittest
import torch
from ds41_model import TargetRuntime
from ds41_suffix_prefill import SuffixPrefill


class Layer(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_id = index
        self.engram = None
        self.attn = SimpleNamespace(
            base=SimpleNamespace(is_kv_source=False, compress_ratio=1, indexer=None)
        )

    def forward(self, h, start, pre, mask):
        return h + self.layer_id + 1, pre

    def hc_pre(self, h, pre):
        return h.mean(2)


class Model(torch.nn.Module):
    def __init__(self, targets):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer(i) for i in range(8))
        self.hc_mult = 2
        self.engram_hash = None
        self.temperature = 0
        self.targets = targets
        self.head = torch.nn.Identity()
        self.norm = torch.nn.Identity()

    def embed(self, ids):
        return torch.stack((ids, ids * 2), -1).to(torch.bfloat16)

    def forward(self, ids, start=0, images=None, token_types=None):
        h = self.embed(ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        features = []
        for layer in self.layers:
            if layer.layer_id in self.targets:
                features.append(h.mean(2))
            h, _ = layer(h, start, None, None)
        logits = h.mean(2)
        return logits[:, -1, 0], logits, torch.cat(features, -1)


class SuffixFixture(SuffixPrefill):
    def _block(self, layer, h, pre, spec, selected, selected_first):
        # Real planner offsets and real feature capture; pointwise toy block.
        # Window-dependency correctness is covered separately by test_prefill_plan.
        h = h[:, spec.query_first - spec.input_first :]
        return h + layer.layer_id + 1, pre, selected, selected_first


class SuffixMtpTests(unittest.TestCase):
    def test_feature_rows_are_before_target_blocks_and_right_aligned(self):
        for targets in ((5, 6, 7), (1, 5, 7)):
            model = Model(targets)
            helpers = SimpleNamespace(
                make_identity_pre_mix=lambda *args: None,
                sample=lambda logits, temperature: logits[:, -1, 0],
                shared_attn=SimpleNamespace(
                    topk_idxs=torch.zeros(1, 33, 1, dtype=torch.int32)
                ),
            )
            args = SimpleNamespace(
                window_size=3,
                kv_source_layers=(2,),
                dspark_target_layer_ids=targets,
                dspark_block_size=5,
            )
            view = SimpleNamespace()

            # Suffix owns a weak reference, so use a weak-referenceable holder.
            class View:
                pass

            view = View()
            suffix = SuffixFixture(model, helpers, args, view)
            ids = torch.arange(33).reshape(1, -1)
            expected = model(ids)
            actual = suffix(ids)
            self.assertTrue(torch.equal(actual[0], expected[0]))
            self.assertTrue(torch.equal(actual[2], expected[2][:, -3:]))
            self.assertEqual(suffix.last_feature_first, 30)
            self.assertEqual(actual[2].shape, (1, 3, 2 * len(targets)))

    def runtime(self, position=33):
        runtime = TargetRuntime.__new__(TargetRuntime)
        runtime._call_lock = threading.RLock()
        runtime._check_context = lambda: None
        runtime.mtp_enabled = True
        runtime._failed = False
        runtime.position = position
        runtime.args = SimpleNamespace(
            dim=2, dspark_target_layer_ids=(5, 6, 7), window_size=3
        )
        self.context = SimpleNamespace(draft_position=0, failed=False)
        runtime._contexts = SimpleNamespace(active=0, contexts={0: self.context})
        self.seeds = []
        runtime.model = SimpleNamespace(
            mtp=[
                SimpleNamespace(
                    main_norm=lambda x: x,
                    main_proj=lambda x: x,
                    attn=SimpleNamespace(
                        seed=lambda x, start: self.seeds.append((x.clone(), start))
                    ),
                )
            ]
        )
        return runtime

    def test_initial_tail_and_subsequent_contiguous_append(self):
        runtime = self.runtime()
        hidden = torch.ones(1, 3, 6, dtype=torch.bfloat16)
        runtime.seed_draft(hidden, initial_tail=True)
        self.assertEqual(self.seeds[0][1], 30)
        self.assertEqual(self.context.draft_position, 33)
        runtime.position = 34
        runtime.seed_draft(hidden[:, :1], 33)
        self.assertEqual(self.context.draft_position, 34)
        self.assertEqual(self.seeds[1][1], 33)
        with self.assertRaises(ValueError):
            runtime.seed_draft(hidden, initial_tail=True)

    def test_tail_cannot_skip_partial_window_or_invent_append(self):
        for rows, start, tail in (
            (2, 0, True),
            (4, 0, True),
            (3, 1, True),
            (3, 30, False),
        ):
            runtime = self.runtime()
            with self.assertRaises(ValueError):
                runtime.seed_draft(
                    torch.ones(1, rows, 6, dtype=torch.bfloat16),
                    start,
                    initial_tail=tail,
                )
            self.assertEqual(self.context.draft_position, 0)
            self.assertEqual(self.seeds, [])

    def test_legacy_full_initial_seed_preserved(self):
        runtime = self.runtime()
        runtime.seed_draft(torch.ones(1, 33, 6, dtype=torch.bfloat16))
        self.assertEqual(self.context.draft_position, 33)
        self.assertEqual(self.seeds[0][1], 0)


if __name__ == "__main__":
    unittest.main()
