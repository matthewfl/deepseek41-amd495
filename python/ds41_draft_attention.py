"""Official DSpark attention flow with native grouped FP8 output weights.

The checkpoint's standalone reference is retained under the DeepSeek MIT license.
Seeding only updates draft window KV; it does not execute a draft FFN.
"""

import torch
import ds41_official_kernels as kernels


class NativeDraftAttention(torch.nn.Module):
    def __init__(self, base, helpers):
        super().__init__()
        self.base, self.helpers = base, helpers

    def seed(self, main_x, start_pos):
        base = self.base
        b, s, _ = main_x.shape
        if s > base.window_size:
            start_pos += s - base.window_size
            main_x = main_x[:, -base.window_size :]
            s = base.window_size
        frequencies = base.freqs_cis[start_pos : start_pos + s]
        kv = base.kv_norm(base.wkv(main_x))
        self.helpers.apply_rotary_emb(kv[..., -base.rope_head_dim :], frequencies)
        kernels.act_quant(kv, 32, "ue8m0", torch.float8_e8m0fnu, True)
        positions = (
            torch.arange(start_pos, start_pos + s, device=kv.device) % base.window_size
        )
        base.window_kv_cache[:b, positions] = kv

    def forward(self, x, start_pos, main_x):
        base = self.base
        assert base.compress_ratio == 0
        b, s, _ = main_x.shape
        self.seed(main_x, start_pos)
        if start_pos == 0:
            return x
        if s != 1:
            raise ValueError("DSpark draft requires one last target feature row")
        block = x.shape[1]
        frequencies = base.freqs_cis[start_pos + s : start_pos + s + block]
        rd = base.rope_head_dim
        qr = base.q_norm(base.wq_a(x))
        q = base.wq_b(qr).unflatten(-1, (base.n_local_heads, base.head_dim))
        self.helpers.apply_rotary_emb(q[..., -rd:], frequencies)
        kv = base.kv_norm(base.wkv(x))
        self.helpers.apply_rotary_emb(kv[..., -rd:], frequencies)
        kernels.act_quant(kv, 32, "ue8m0", torch.float8_e8m0fnu, True)
        indices = self.helpers.get_dspark_topk_idxs(
            base.window_size, b, block, start_pos
        ).to(device=q.device)
        kv = torch.cat([base.window_kv_cache[:b], kv], dim=1)
        output = kernels.sparse_attn(q, kv, base.attn_sink, indices, base.softmax_scale)
        self.helpers.apply_rotary_emb(output[..., -rd:], frequencies, True)
        output = base.wo_a(output.reshape(b, block, base.n_local_groups, -1))
        return base.wo_b(output.flatten(2))
