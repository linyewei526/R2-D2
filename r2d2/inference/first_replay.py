"""Fixed-width First replay with GPU-resident page indices and the original complete self-fed head."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.dspark_components.dspark_draft import DraftForwardResult

from .paged_tree_kernel import attend


@triton.jit
def _pages(table, slot, count, loc, pages, stride: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    n = tl.load(count)
    if tl.program_id(0) * B < n + 16:
        hist = tl.load(table + tl.load(slot).to(tl.int64) * stride + i, i < n, 0)
        trial = tl.load(loc + i - n, (i >= n) & (i < n + 16), 0)
        tl.store(pages + i, tl.where(i < n, hist, trial), i < n + 16)


class FirstReplay:
    def __init__(self, w, kw):
        self.w = w
        model = w.draft_model
        self.pool = w.draft_model_runner.token_to_kv_pool
        self.table = w.model_runner.req_to_token_pool.req_to_token
        ids = kw["draft_input"].bonus_tokens.reshape(1)
        dev = ids.device
        self.ids = torch.full((16,), int(w._proposer._mask_token_id), dtype=torch.long, device=dev)
        self.loc = kw["verify_window"].verify_cache_loc_2d[0, :16].clone()
        self.pos = kw["verify_window"].positions_2d[0, :16].clone()
        self.slot = kw["batch"].req_pool_indices.clone()
        self.ids[:1].copy_(ids)
        self.tail = torch.ones((16, 16), dtype=torch.bool, device=dev)
        self.pages = torch.empty(self.table.shape[1] + 16, dtype=torch.int32, device=dev)
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, out_cache_loc=self.loc)

        def compute():
            _pages[(triton.cdiv(len(self.pages), 128),)](
                self.table, self.slot, self.pos, self.loc, self.pages, self.table.stride(0), 128
            )
            with forward_context(ForwardContext(attn_backend=self)):
                hidden = model(self.ids, self.pos, batch).hidden_states
            w._draft_sampler(hidden, self.ids)
            return hidden

        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            compute()
        torch.cuda.current_stream().wait_stream(st)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=st):
            self.hidden = compute()

    def forward(self, q, k, v, layer, batch, save_kv_cache, **kw):
        self.pool.set_kv_buffer(layer, self.loc, k, v)
        key, value = self.pool.get_kv_buffer(layer.layer_id)
        return attend(q, key, value, self.pages, self.pos[:1], self.tail, layer)

    def replay(self, kw):
        self.ids[:1].copy_(kw["draft_input"].bonus_tokens.flatten())
        self.loc.copy_(kw["verify_window"].verify_cache_loc_2d[0, :16])
        self.pos.copy_(kw["verify_window"].positions_2d[0, :16])
        self.slot.copy_(kw["batch"].req_pool_indices)
        self.graph.replay()
        return DraftForwardResult(
            draft_block_ids=self.ids.view(1, 16),
            raw_hidden=self.hidden,
            draft_hidden_3d=self.hidden.view(1, 16, -1),
            can_run_graph=True,
        )


def install(worker):
    original = worker._proposer._run_forward
    engine = None

    def run(**kw):
        nonlocal engine
        if kw["bs"] != 1 or kw["draft_sampler"] is None:
            return original(**kw)
        if engine is None:
            engine = FirstReplay(worker, kw)
        result = engine.replay(kw)
        return result

    worker._proposer._run_forward = run
