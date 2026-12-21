from . import SAMPLING

"""Build, bucket and verify a first-inclusive prefix tree on the GPU, including selection and KV commit."""
from contextlib import contextmanager
from copy import copy

import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

from .sglang_second import SecondPagedAttention
from .tree import PrefixTree, _index
from .tree_sampling import TreeSampler


@triton.jit
def _ancestors(owner, depth, path, tail, count, executed, Q: tl.constexpr, W: tl.constexpr):
    q = tl.program_id(0)
    n = tl.load(count)
    if q == 0:
        tl.store(executed, Q)
    i = tl.arange(0, W)
    row = tl.load(owner + q, q < n, 0)
    dq = tl.load(depth + q, q < n, 0)
    dk = tl.load(depth + i, i < n, 0)
    ancestor = tl.load(path + row * 17 + dk, i < n, 0)
    ok = ((q < n) & (i < n) & (dk <= dq) & (ancestor == i)) | ((q >= n) & (i == q))
    tl.store(tail + q * Q + i, ok, i < Q)


@contextmanager
def fused_preparation(model, locations, pool):
    from .tree_fastops import fused_prepare

    saved = []
    for item in model.model.layers:
        layer = item.self_attn
        saved.append((layer, layer.forward_prepare_native))

        def prepare(positions, hidden_states, a=layer):
            return fused_prepare(a, positions, hidden_states, locations, pool)

        layer.forward_prepare_native = prepare
    try:
        yield
    finally:
        for layer, fn in saved:
            layer.forward_prepare_native = fn


class GpuTree:
    sizes = (24, 32)

    def __init__(
        self,
        runner,
        batch,
        info,
        table,
        slots,
        branches,
        anchor,
        scratch,
        destination,
        first_logits,
        review,
    ):
        n = 5
        self.witness = torch.zeros((n, n, 16), device=table.device)
        self.tree = PrefixTree(table.device, n)
        dev = table.device
        if SAMPLING:
            from .shared_verifier import SharedVerifier

            self.sampler = TreeSampler(max(self.sizes), dev)
            self.verifier = SharedVerifier(first_logits, dev)
        self.limits = torch.full((n,), 16, device=dev, dtype=torch.int32)
        self.priority = torch.zeros(n * 16, device=dev, dtype=torch.int32)
        self.executed = torch.empty(1, device=dev, dtype=torch.int32)
        self.branches = branches.clone()
        self.anchor = anchor.flatten().clone()
        self.slots = slots.clone()
        self.prefix = torch.zeros(1, device=dev, dtype=torch.long)
        self.scratch = scratch.clone()
        self.dest = destination.clone()
        self.pool = runner.token_to_kv_pool
        from .tree_fastops import CommitKV

        self.commit_kv = CommitKV(self.pool)
        self.lengths = torch.zeros(n, device=dev, dtype=torch.long)
        self.winner = self.lengths[:1].clone()
        self.chosen = self.branches[0].clone()
        self.fold = True
        self.bonus = self.winner.clone()
        self.correct = self.winner.clone()
        self.choice = torch.empty(17, device=dev, dtype=torch.long)
        self.contexts = {}
        max_prefix = table.size(1)
        adaptive = SAMPLING

        def forward(q, long_context=False):
            att, b, mask = self.contexts[q]
            tree = self.tree
            if adaptive:
                att.history_kernel = ((64, 4) if q <= 32 else (128, 1)) if long_context else (64, 1)
            _ancestors[(q,)](
                tree.owner,
                tree.depth,
                tree.paths,
                mask,
                tree.count,
                self.executed,
                q,
                triton.next_power_of_2(q),
            )
            b.positions.copy_(self.prefix + tree.depth[:q])
            w = att.wrapper
            from .tree_metadata import stage_pages

            stage_pages(table, self.slots, self.scratch[:q], self.prefix, w._paged_kv_indices_buf)
            fuse = fused_preparation(runner.model, b.out_cache_loc, self.pool)
            with fuse, forward_context(ForwardContext(attn_backend=att)):
                out = runner.model(b.input_ids, b.positions, b)
            rows = tree.paths
            from .tree_metadata import select

            choice = self.choice
            draws = (
                self.verifier.draw(self.sampler, out.next_token_logits, tree, self.branches)
                if SAMPLING
                else out.next_token_logits.argmax(-1)
            )
            select[(1,)](
                draws,
                rows,
                self.branches,
                self.lengths,
                self.winner,
                self.correct,
                self.bonus,
                self.chosen,
                choice,
                tree.caps,
                n,
                True,
            )
            self.commit_kv(self.scratch, self.dest, choice, self.correct)
            if not hasattr(self, "output"):
                self.output = copy(out)
                for attr in ("next_token_logits", "hidden_states", "last_hidden_states"):
                    src = getattr(out, attr, None)
                    if self.fold and attr == "next_token_logits":
                        setattr(self.output, attr, None)
                    elif src is not None:
                        setattr(self.output, attr, torch.empty_like(src[:17]))
            for attr in ("next_token_logits", "hidden_states", "last_hidden_states"):
                src = getattr(out, attr, None)
                if src is not None and getattr(self.output, attr) is not None:
                    torch.index_select(src, 0, choice, out=getattr(self.output, attr))

        for q in self.sizes:
            att = SecondPagedAttention(
                self.pool,
                runner.attn_backend,
                runner.model.model.layers[0].self_attn,
                q,
                max_prefix + q,
                True,
            )
            att.token_to_kv_pool = self.pool
            att.req_to_token_pool = runner.req_to_token_pool
            att.wrapper.plan(
                att.q_indptr,
                torch.tensor([0, max_prefix + q], dtype=torch.int32),
                torch.zeros(max_prefix + q, device=dev, dtype=torch.int32),
                att.last_page_len,
                att.attn.num_heads,
                att.attn.num_kv_heads,
                att.attn.head_dim,
                1,
                packed_custom_mask=torch.zeros(
                    triton.cdiv((max_prefix + q) * q, 8), dtype=torch.uint8, device=dev
                ),
                causal=False,
                sm_scale=att.attn.scaling,
                q_data_type=self.pool.dtype,
                kv_data_type=self.pool.dtype,
                disable_split_kv=True,
            )
            vb = copy(batch)
            vb.forward_mode = ForwardMode.TARGET_VERIFY
            pi = copy(info)
            pi.draft_token = self.tree.tokens[:q]
            pi.positions = torch.zeros(q, device=dev, dtype=torch.long)
            pi.draft_token_num = q
            vb.input_ids = pi.draft_token
            vb.spec_info = pi
            vb.out_cache_loc = self.scratch[:q]
            b = ForwardBatch.init_new(
                vb,
                runner,
                capture_hidden_mode=pi.capture_hidden_mode,
                return_hidden_states_before_norm=False,
            )
            b.input_ids = pi.draft_token
            b.positions = pi.positions
            tail = torch.empty((q, q), device=dev, dtype=torch.bool)
            att.tree_geometry = (self.prefix, tail)
            self.contexts[q] = (att, b, tail)
        self.graph = torch.cuda.CUDAGraph()
        # Warm all supported GEMM shapes. Safe warmup uses one-node identical paths.
        self.branches.zero_()
        self.scratch.copy_(scratch)

        def index():
            engine, sampler = review
            from .native_witnesses import stage
            from .rejoined_views import score

            _, prob, base, bias = engine.output
            self.limits[1:].copy_((engine.b + engine.span).clamp_max(16))
            priority, votes = score(
                self.branches,
                engine.b,
                self.limits[1:],
                sampler.stock.corrected_out,
                sampler.probability,
                sampler.selected_bias,
                base,
                bias,
                prob,
            )
            self.priority.copy_(priority.flatten())
            stage(votes, self.witness)
            t = self.tree
            _index[(1,)](
                self.branches,
                self.anchor,
                t.tokens,
                t.depth,
                t.owner,
                t.paths,
                t.count,
                t.caps,
                self.priority,
                n,
                self.limits,
                self.witness,
            )

        st = torch.cuda.Stream(device=dev)
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            index()
            for q in self.sizes:
                forward(q)
        torch.cuda.current_stream().wait_stream(st)
        with torch.cuda.graph(self.graph, stream=st):
            if SAMPLING:
                self.sampler.advance()
            index()
            low = 0
            for q in self.sizes:
                live = (self.tree.count[0] > low) & (self.tree.count[0] <= q)
                if adaptive:
                    for long_context in (False, True):
                        selected = live & (
                            (self.prefix[0] >= 640) if long_context else (self.prefix[0] < 640)
                        )
                        self.graph.begin_capture_to_if_node(selected)
                        forward(q, long_context)
                        self.graph.end_capture_to_conditional_node()
                else:
                    self.graph.begin_capture_to_if_node(live)
                    forward(q)
                    self.graph.end_capture_to_conditional_node()
                low = q

    def replay(self, slots, prefix, branches, anchor, scratch, dest):
        from .graph_inputs import stage_tree

        stage_tree(self, slots, prefix, branches, anchor, scratch, dest)
        if SAMPLING:
            self.verifier.refresh()
        self.graph.replay()
        return copy(self.output)
