"""Experimental cold-text dependency-cone execution after the last KV source.

The official block equations remain grouped here, instead of modifying cache,
quantization or expert policy code. Full prefix KV/index sources execute first;
decoder queries shrink while their raw-KV dependency prefix remains available.
This changes projection batch shapes and needs full-model numerical validation.
"""

from contextlib import nullcontext
import weakref
import torch
from ds41_indexer import QueryTiledIndexer
from ds41_official_kernels import act_quant
from ds41_prefill_plan import suffix_plan


class SuffixPrefill:
    def __init__(self, model, helpers, args, expert_view):
        self.model = weakref.ref(model)
        self.view = weakref.ref(expert_view)
        self.helpers = helpers
        self.original = model.forward.__func__
        self.layers = len(model.layers)
        self.window = args.window_size
        self.sources = tuple(args.kv_source_layers)
        self.cut = max(self.sources)
        self.calls = self.fallbacks = self.query_rows = self.full_query_rows = 0
        self.last_layer = -1
        self.progress = None
        self.targets = tuple(args.dspark_target_layer_ids)
        if len(set(self.targets)) != len(self.targets) or any(
            target < 0 or target >= self.layers for target in self.targets
        ):
            raise ValueError("invalid suffix MTP feature layers")
        self.last_feature_first = None
        for layer in list(model.layers)[self.cut + 1 :]:
            base = layer.attn.base
            if (
                layer.engram is not None
                or base.is_kv_source
                or base.compress_ratio != 1
            ):
                raise ValueError(
                    "suffix prefill requires decoder-only layers after the final source"
                )
            if base.indexer is not None and not isinstance(
                base.indexer.forward, QueryTiledIndexer
            ):
                raise ValueError(
                    "suffix prefill requires bounded decoder index scoring"
                )

    @torch.inference_mode()
    def __call__(self, input_ids, start_pos=0, images=None, token_types=None):
        model = self.model()
        if model is None:
            raise RuntimeError("suffix model owner was released")
        if (
            start_pos
            or images is not None
            or token_types is not None
            or input_ids.shape[1] <= 2 * self.window
            or getattr(model.head, "all_positions", False)
        ):
            self.fallbacks += 1
            return self.original(model, input_ids, start_pos, images, token_types)
        end = input_ids.shape[1]
        plan = suffix_plan(end, self.layers, self.window, self.sources)
        hashes = (
            model.engram_hash(input_ids, 0, None)
            if model.engram_hash is not None
            else None
        )
        h = model.embed(input_ids).unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        pre = self.helpers.make_identity_pre_mix(h, model.hc_mult)
        selected = None
        selected_first = 0
        main_hiddens = []
        feature_rows = min(self.window, end)
        for layer, spec in zip(model.layers, plan):
            self.last_layer = layer.layer_id
            if self.progress is not None:
                self.progress(spec, "enter")
            if layer.layer_id <= self.cut:
                if layer.engram is not None:
                    h = layer.engram(
                        h, hashes[:, :, layer.engram.layer_hash_index, :], None
                    )
                if layer.layer_id in self.targets:
                    main_hiddens.append(h[:, -feature_rows:].mean(dim=2))
                h, pre = layer(h, 0, pre, None)
                if layer.layer_id == self.cut:
                    # Source stored compressed indices with the full raw prefix
                    # as offset. Keep canonical compressed positions for reuse.
                    original = self.helpers.shared_attn.topk_idxs
                    selected = torch.where(original < 0, -1, original - end)
                    selected_first = 0
            else:
                if layer.layer_id in self.targets:
                    if h.shape[1] < feature_rows:
                        raise RuntimeError("suffix dropped live MTP window features")
                    main_hiddens.append(h[:, -feature_rows:].mean(dim=2))
                h, pre, selected, selected_first = self._block(
                    layer, h, pre, spec, selected, selected_first
                )
            if self.progress is not None:
                self.progress(spec, "submitted")
        h = model.layers[-1].hc_pre(h, pre)
        logits = model.head(model.norm(h))
        output = self.helpers.sample(logits, model.temperature)
        self.calls += 1
        self.full_query_rows += end * self.layers
        self.query_rows += sum(s.queries for s in plan)
        # Draft seeding only consumes the final window. Return its real logical
        # rows, rather than allocating fabricated/unused prefix features.
        main_hidden = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
        self.last_feature_first = end - feature_rows if main_hiddens else None
        return output, logits, main_hidden

    def _block(self, layer, h, pre, spec, selected, selected_first):
        query_offset = spec.query_first - spec.input_first
        raw_offset = spec.raw_kv_first - spec.input_first
        residual = h[:, query_offset:]
        attn_pre, post, comb = layer.hc_mixes(
            residual, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
        )
        value = layer.attn_norm(layer.hc_pre(h[:, raw_offset:], pre[:, raw_offset:]))
        attention, selected, selected_first = self._attention(
            layer.attn, value, spec, selected, selected_first
        )
        value = layer.hc_post(attention, residual, post, comb)
        residual = value
        ffn_pre, post, comb = layer.hc_mixes(
            value, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
        )
        value = layer.ffn_norm(layer.hc_pre(value, attn_pre))
        view = self.view()
        with (
            view.routed_positions(spec.query_first, "prefill")
            if view is not None
            else nullcontext()
        ):
            value = layer.ffn(value, None)
        return (
            layer.hc_post(value, residual, post, comb),
            ffn_pre,
            selected,
            selected_first,
        )

    def _attention(self, adapter, value, spec, selected, selected_first):
        base = adapter.base
        query_value = value[:, spec.query_first - spec.raw_kv_first :]
        b, queries, _ = query_value.shape
        rd = base.rope_head_dim
        frequencies = base.freqs_cis[spec.query_first : spec.end]
        qr = base.q_norm(base.wq_a(query_value))
        q = base.wq_b(qr).unflatten(-1, (base.n_local_heads, base.head_dim))
        self.helpers.apply_rotary_emb(q[..., -rd:], frequencies)
        kv = base.kv_norm(base.wkv(value))
        self.helpers.apply_rotary_emb(
            kv[..., -rd:], base.freqs_cis[spec.raw_kv_first : spec.end]
        )
        act_quant(kv, 32, "ue8m0", torch.float8_e8m0fnu, True)
        win = base.window_size
        if spec.end <= win:
            base.window_kv_cache[:b, : spec.end] = kv
        else:
            cutoff = spec.end % win
            tail = kv[:, -win:]
            base.window_kv_cache[:b, cutoff:win] = tail[:, : win - cutoff]
            base.window_kv_cache[:b, :cutoff] = tail[:, win - cutoff :]
        positions = torch.arange(spec.query_first, spec.end, device=value.device)
        offsets = torch.arange(1 - win, 1, device=value.device)
        raw = positions[:, None] + offsets
        raw = torch.where(raw < 0, -1, raw - spec.raw_kv_first).int()
        raw = raw.unsqueeze(0).expand(b, -1, -1).contiguous()
        if base.is_index_source:
            if base.indexer.freqs_cis is None:
                base.indexer.freqs_cis = base.freqs_cis
            selected = base.indexer.forward.suffix(query_value, qr, spec.query_first, 0)
            selected_first = spec.query_first
        if selected is None:
            raise RuntimeError("decoder suffix has no source index selection")
        first = spec.query_first - selected_first
        indices = selected[:, first : first + queries]
        if indices.shape[1] != queries:
            raise RuntimeError("decoder suffix index rows do not cover queries")
        indices = torch.where(indices < 0, -1, indices + kv.shape[1])
        compressed = self.helpers.shared_attn.compress_kv[:b, : spec.end]
        keys = torch.cat([kv, compressed], dim=1)
        indices = torch.cat([raw, indices], dim=-1)
        output = adapter.sparse_attention(
            q, keys, base.attn_sink, indices, base.softmax_scale
        )
        self.helpers.apply_rotary_emb(output[..., -rd:], frequencies, True)
        output = base.wo_a(output.reshape(b, queries, base.n_local_groups, -1))
        return base.wo_b(output.flatten(2)), selected, selected_first

    def stats(self):
        return dict(
            mode="cold_text_suffix_after_last_kv_source",
            calls=self.calls,
            fallbacks=self.fallbacks,
            full_query_rows=self.full_query_rows,
            executed_query_rows=self.query_rows,
            last_layer=self.last_layer,
            last_feature_first=self.last_feature_first,
        )
