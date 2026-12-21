from types import SimpleNamespace

import torch
import triton
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

from . import SAMPLING
from .sglang_second import SecondPagedAttention


class BatchSecond:
    def __init__(self, d, backend, scratch_begin, k):
        self.d = d
        self.k = k
        self.q = k * d.block_size
        self.span = 10
        dev = d.device
        self.locations = torch.arange(scratch_begin, scratch_begin + self.q, device=dev)
        self.attention = SecondPagedAttention(
            d.pool, backend, d.second.layers[0].self_attn, self.q, d.max_kv_len + self.q, True
        )
        self.batch = SimpleNamespace(forward_mode=d.batch.forward_mode, out_cache_loc=self.locations)
        self.b = torch.zeros(k, dtype=torch.long, device=dev)
        rows = torch.arange(self.q, device=dev)
        self.depth = rows % 16
        self.branch = rows // 16
        self.same = self.branch[:, None] == self.branch[None, :]
        self.pos = torch.empty_like(rows)
        self.tail = torch.ones((self.q, self.q), dtype=torch.bool, device=dev)
        self.prefix_device = torch.zeros(1, device=dev, dtype=torch.long)
        self.attention.tree_geometry = (self.prefix_device, self.tail)
        self.attention.plan(
            torch.zeros(d.max_kv_len + self.q, dtype=torch.int32, device=dev), d.max_kv_len, 0
        )
        w = self.attention
        limit = d.max_kv_len + self.q
        w.wrapper.plan(
            w.q_indptr,
            torch.tensor([0, limit], dtype=torch.int32),
            torch.zeros(limit, device=dev, dtype=torch.int32),
            w.last_page_len,
            w.attn.num_heads,
            w.attn.num_kv_heads,
            w.attn.head_dim,
            1,
            packed_custom_mask=torch.zeros(
                triton.cdiv(limit * self.q, 8), dtype=torch.uint8, device=dev
            ),
            causal=False,
            sm_scale=w.attn.scaling,
            q_data_type=d.pool.dtype,
            kv_data_type=d.pool.dtype,
            disable_split_kv=True,
        )
        mask_ids = torch.full((self.q,), d.mask_id, device=dev, dtype=torch.long)
        adapter = d.second.condition_adapter
        d.second.mask_condition = adapter.proj(adapter.norm(d.embed(mask_ids)))[:1].clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.compute()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.compute()

    def compute(self):
        d = self.d
        fixed = self.depth < self.b[self.branch]
        tokens = d.first_tokens[0, self.depth]
        ids = torch.where(fixed, tokens, d.mask_id)
        with forward_context(ForwardContext(attn_backend=self.attention)):
            hidden = d.second(
                d.h1[self.depth], d.embed(ids), d.probability[self.depth], fixed, self.pos, self.batch
            )
        if SAMPLING:
            from .stochastic_repair import sample_suffixes as solve
        else:
            from .transition_cache import solve
        j = torch.arange(self.span, device=hidden.device)
        indexes = (self.b[:, None] + j).clamp_max(15)
        flat = (16 * torch.arange(self.k, device=hidden.device)[:, None] + indexes).flatten()
        base = d.first.compute_base_logits(hidden.index_select(0, flat))[0].view(self.k, self.span, -1)
        return solve(base, d, self.b)

    def __call__(self, h1, tokens, anchor, positions, table, slots, prefix, cuts, probability):
        d = self.d
        d.h1.copy_(h1)
        from .graph_inputs import stage_second

        stage_second(self, tokens, anchor, probability, cuts, positions, prefix)
        from .tree_metadata import stage_pages

        stage_pages(
            table,
            slots,
            self.locations,
            self.prefix_device,
            self.attention.wrapper._paged_kv_indices_buf,
        )
        self.graph.replay()
        return self.output
