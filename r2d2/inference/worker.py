import os
from pathlib import Path

import torch
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyResult,
    verify_logits_adjustments_are_noop,
)

from . import SAMPLING
from .policy import CompleteFirstSampler
from .scratch_kv import allocate_branch_scratch
from .sglang_second import SecondDecode as MixedSecondDecode
from .sglang_second import load_serving_second
from .stage_repair import publish


class SecondKVWriter:
    def __init__(self, first, second, pool):
        self.second, self.pool, self.pending = second, pool, None
        self.original_write, self.original_project = (
            first.write_target_hidden_kv,
            first.project_target_hidden,
        )
        first.write_target_hidden_kv, first.project_target_hidden = self.write, self.project

    def write(self, *, target_hidden, pool, positions, cache_loc, cache_loc_2d=None, commit_lens=None):
        self.pending = dict(
            positions=positions, cache_loc=cache_loc, cache_loc_2d=cache_loc_2d, commit_lens=commit_lens
        )
        try:
            return self.original_write(target_hidden=target_hidden, pool=pool, **self.pending)
        finally:
            self.pending = None

    def project(self, hidden):
        projected = self.original_project(hidden)
        if self.pending is not None:
            self.second.write_target_hidden_kv(target_hidden=projected, pool=self.pool, **self.pending)
        return projected


class SecondWorker(dspark_worker_v2.DSparkWorkerV2):
    def __init__(self, server_args, gpu_id, ps, nccl_port, target_worker):
        self.count = 5
        super().__init__(server_args, gpu_id, ps, nccl_port, target_worker)
        if self._verify_planner.is_compact_mode or self.ps.tp_rank != 0:
            raise ValueError("Static verification and TP=1 required")
        self.second = load_serving_second(Path(os.environ["R2D2_SECOND"]), self.device)
        if not SAMPLING:
            from .first_replay import install

            install(self)
        self.original_propose = self._proposer.propose
        self._proposer.propose = self._propose
        self.original_prepare = self._verify_executor._forward_prepared_verify
        self._verify_executor._forward_prepared_verify = self._prepare
        self.pending = None
        self.pending_accept = None
        # The ordinary non-compact path also calls the adjustments hook when
        # every adjustment is off. A folded plain-greedy verify has already
        # reduced logits to accepted lengths and bonus tokens inside the graph.
        from sglang.srt.speculative.dspark_components import dspark_verify

        original_adjust = dspark_verify.apply_dflash_verify_logits_adjustments

        def adjust(**kw):
            info = kw["sampling_info"]
            if (
                kw["next_token_logits"] is None
                and self.pending_accept is not None
                and info.is_all_greedy != SAMPLING
                and verify_logits_adjustments_are_noop(info)
            ):
                return
            return original_adjust(**kw)

        dspark_verify.apply_dflash_verify_logits_adjustments = adjust
        self.native_accept = self._verify_executor.accept_and_finalize
        self._verify_executor.accept_and_finalize = self._accept_winner

    def _accept_winner(self, **kw):
        if self.pending_accept is None:
            return self.native_accept(**kw)
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            AcceptOuts,
            BuildOutTokens,
            FinalizeAcceptLens,
        )

        lens, bonus = self.pending_accept
        self.pending_accept = None
        finalized = FinalizeAcceptLens.execute(
            correct_len=lens, cap_trim_lens=torch.zeros_like(lens), prefix_lens=kw["prefix_lens"]
        )
        tokens = BuildOutTokens.execute(
            draft_tokens=kw["draft_tokens"],
            correct_len=lens,
            bonus=bonus,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            gamma=self.gamma,
        )
        return AcceptOuts(
            correct_len=lens,
            bonus=bonus,
            cap_trim_lens=finalized.cap_trim_lens,
            commit_lens=finalized.commit_lens,
            new_seq_lens=finalized.new_seq_lens,
            out_tokens=tokens,
        )

    def _maybe_build_draft_sampler(self):
        stock = super()._maybe_build_draft_sampler()
        if stock is None:
            return None
        return CompleteFirstSampler(stock)

    def init_cuda_graphs(self):
        super().init_cuda_graphs()
        first = self.draft_model_runner
        self.second_decode = MixedSecondDecode(
            self.second,
            self.draft_model,
            first.attn_backend,
            first.token_to_kv_pool,
            self.target_worker.model_runner.model.get_input_embeddings(),
            self.gamma,
            first.req_to_token_pool.req_to_token.shape[1],
            True,
        )
        self.kv_writer = SecondKVWriter(self.draft_model, self.second, self.second_decode.pool)
        from .batch_second import BatchSecond

        self.batch_second = BatchSecond(
            self.second_decode, first.attn_backend, first.token_to_kv_pool.size + 1, self.count - 1
        )
        print("R2-D2 ready: First + 4 repairs, T =", int(SAMPLING), flush=True)

    @torch.inference_mode()
    def _propose(self, **kw):
        proposal = self.original_propose(**kw)
        if SAMPLING and kw["batch"].sampling_info.is_all_greedy:
            # SGLang's own startup probe requests greedy tokens. Keep its native path.
            self.pending = None
            return proposal
        if not proposal.folded or kw["bs"] != 1:
            raise RuntimeError("One complete folded First proposal required")
        self.pending = proposal, kw["verify_window"], kw["batch"].req_pool_indices
        return proposal

    def _prepare(self, *, batch, verify_input, seq_lens_cpu_backup, seq_lens_sum_backup):
        if self.pending is None:
            return self.original_prepare(
                batch=batch,
                verify_input=verify_input,
                seq_lens_cpu_backup=seq_lens_cpu_backup,
                seq_lens_sum_backup=seq_lens_sum_backup,
            )
        if batch.sampling_info.is_all_greedy == SAMPLING or not verify_logits_adjustments_are_noop(
            batch.sampling_info
        ):
            raise ValueError("Use the configured temperature without logit adjustments")
        proposal, window, slots = self.pending
        self.pending = None
        first = proposal.draft_block.draft_tokens
        anchor = proposal.draft_block_ids[:, :1]
        k = self.count - 1
        table = self.model_runner.req_to_token_pool.req_to_token
        cuts = self._draft_sampler.boundary.clone()
        engine = self.batch_second
        repaired = engine(
            proposal.draft_hidden[0],
            first,
            anchor,
            window.positions_2d[0, : self.gamma],
            table,
            slots,
            verify_input.positions[:1],
            cuts[:k],
            self._draft_sampler.probability,
        )
        branches = torch.cat((first, repaired[0]), 0)
        review = (engine, self._draft_sampler)
        from .gpu_tree import GpuTree

        runner = self.target_worker.model_runner
        allocator = runner.token_to_kv_pool_allocator
        scratch = allocate_branch_scratch(allocator, batch.tree_cache, 1 + self.gamma * self.count)
        try:
            if not hasattr(self, "device_tree"):
                self.device_tree = GpuTree(
                    runner,
                    batch,
                    verify_input,
                    table,
                    slots,
                    branches,
                    anchor,
                    scratch,
                    batch.out_cache_loc,
                    self._draft_sampler.stock.corrected_out,
                    review,
                )
            g = self.device_tree
            out = g.replay(
                slots, verify_input.positions[:1], branches, anchor, scratch, batch.out_cache_loc
            )
            if batch.has_grammar or batch.return_logprob or not proposal.folded:
                raise ValueError("Plain folded decoding required")
            self.pending_accept = (g.correct.to(torch.int32), g.bonus.clone())
            publish(g.chosen, first, verify_input.draft_token, self.gamma)
            # Output must outlive the next overlapped replay.
            for key in ("next_token_logits", "hidden_states", "last_hidden_states"):
                value = getattr(out, key, None)
                if value is not None:
                    setattr(out, key, value.clone())
        finally:
            allocator.free(scratch)
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        batch.input_ids = verify_input.draft_token
        batch.spec_info = verify_input
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup
        return TargetVerifyResult(logits_output=out, can_run_cuda_graph=False)


def run_scheduler(*args, **kwargs):
    dspark_worker_v2.DSparkWorkerV2 = SecondWorker
    return run_scheduler_process(*args, **kwargs)
