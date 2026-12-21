"""SGLang-native Second Drafter with DynamicClean on the stock FlashInfer kernels."""

from types import SimpleNamespace

import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper, packbits
from safetensors.torch import load_file
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.dflash import DFlashDecoderLayer
from sglang.srt.models.dspark import DSparkDraftMixin
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from .second_asset import FORMAT, read_json


class ServingSecondDrafter(DSparkDraftMixin, nn.Module):
    """Reuse the First Drafter's decoder, tensor fusions, norms, and KV writer."""

    def __init__(self, config):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(
            DFlashDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.condition_adapter = nn.Module()
        self.condition_adapter.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.condition_adapter.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self._fused_kv_write_cache = None

    @staticmethod
    def project_target_hidden(projected_hidden):
        # The stock DSpark writer receives the already projected Target prefix.
        return projected_hidden

    def forward(self, h1, condition, probability, fixed, positions, batch):
        adapted = self.mask_condition
        p = probability.to(h1.dtype).unsqueeze(-1)
        z0 = torch.where(fixed[:, None], condition, p * h1 + (1 - p) * adapted)
        hidden, residual = z0, None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, batch, residual)
        hidden, _ = self.final_norm(hidden, residual)
        return hidden


def load_serving_second(root, device):
    raw = read_json(root / "config.json")
    if raw.get("second_drafter_format") != FORMAT:
        raise ValueError("unsupported Second Drafter export")
    config = Qwen3Config.from_dict(raw["first_drafter_config"])
    config.num_hidden_layers = raw["num_hidden_layers"]
    config.layer_types = raw["layer_types"]
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        model = ServingSecondDrafter(config)

    # The checkpoint has the training layer layout. Pack the same Q/K/V and
    # gate/up tensor groups used when the First Drafter is loaded by SGLang.
    weights = load_file(root / "model.safetensors", device="cpu")
    for i in range(config.num_hidden_layers):
        for prefix, fused, parts in (
            (f"layers.{i}.self_attn", "qkv_proj", ("q_proj", "k_proj", "v_proj")),
            (f"layers.{i}.mlp", "gate_up_proj", ("gate_proj", "up_proj")),
        ):
            weights[f"{prefix}.{fused}.weight"] = torch.cat(
                [weights.pop(f"{prefix}.{part}.weight") for part in parts], dim=0
            )
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval()


def dynamic_clean_verify_mask(prefix_len, draft_len, boundary, device):
    """One serving block. Fixed queries see history and fixed keys only."""
    positions = torch.arange(draft_len, device=device)
    repair_query = positions[:, None] >= boundary
    fixed_key = positions[None, :] < boundary
    history = torch.ones((draft_len, prefix_len), dtype=torch.bool, device=device)
    return torch.cat((history, repair_query | fixed_key), dim=1)


class SecondPagedAttention:
    """Use the First Drafter's FlashInfer paged prefill kernel with a custom mask."""

    def __init__(self, pool, first_backend, attn, block_size, max_kv_len, use_graph):
        self.pool = pool
        self.device = pool.device
        self.block_size = block_size
        self.attn = attn
        self.backend = first_backend.prefill_backend
        self.q_indptr = torch.tensor([0, block_size], dtype=torch.int32)
        self.last_page_len = torch.ones(1, dtype=torch.int32)
        buffers = {}
        if use_graph:

            def buffer(size, dtype=torch.int32):
                return torch.empty(size, dtype=dtype, device=self.device)

            buffers = dict(
                qo_indptr_buf=buffer(2),
                paged_kv_indptr_buf=buffer(2),
                paged_kv_indices_buf=buffer(max_kv_len),
                paged_kv_last_page_len_buf=buffer(1),
                custom_mask_buf=buffer((block_size * max_kv_len + 7) // 8, torch.uint8),
                mask_indptr_buf=buffer(2),
            )
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            first_backend.workspace_buffer,
            "NHD",
            use_cuda_graph=use_graph,
            backend=self.backend,
            **buffers,
        )

    def plan(self, one_token_pages, prefix_len, boundary):
        total = prefix_len + self.block_size
        mask = dynamic_clean_verify_mask(prefix_len, self.block_size, boundary, self.device)
        compressed = packbits(mask.flatten(), bitorder="little")
        indptr = torch.tensor([0, total], dtype=torch.int32)
        self.wrapper.plan(
            self.q_indptr,
            indptr,
            one_token_pages,
            self.last_page_len,
            self.attn.num_heads,
            self.attn.num_kv_heads,
            self.attn.head_dim,
            1,
            packed_custom_mask=compressed,
            causal=False,
            sm_scale=self.attn.scaling,
            q_data_type=self.pool.dtype,
            kv_data_type=self.pool.dtype,
        )

    def forward(self, q, k, v, layer, batch, save_kv_cache):
        if k is not None:
            self.pool.set_kv_buffer(layer, batch.out_cache_loc, k, v)
        key, val = self.pool.get_kv_buffer(layer.layer_id)
        if hasattr(self, "tree_geometry"):
            from .paged_tree_kernel import attend

            prefix, tail = self.tree_geometry
            if hasattr(self, "history_kernel"):
                from .history_attention import run

                h, hk, d = layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim
                qo = q.reshape(-1, h, d)
                return run(
                    qo,
                    key.view(-1, hk, d),
                    val.view(-1, hk, d),
                    self.wrapper._paged_kv_indices_buf,
                    prefix,
                    tail,
                    layer.scaling,
                    *self.history_kernel,
                ).flatten(1)
            return attend(q, key, val, self.wrapper._paged_kv_indices_buf, prefix, tail, layer)
        pages = (key.unsqueeze(1), val.unsqueeze(1))
        return self.wrapper.run(q.reshape(-1, layer.tp_q_head_num, layer.head_dim), pages).flatten(1)


class SecondDecode:
    """Fixed-size repair block, with the native draft graph kept independently."""

    def __init__(
        self,
        second,
        first,
        first_backend,
        first_pool,
        target_embedding,
        block_size,
        max_kv_len,
        use_graph,
    ):
        self.second = second
        self.first = first
        self.embed = target_embedding
        self.block_size = block_size
        self.device = first_pool.device
        self.max_kv_len = max_kv_len
        attn = second.layers[0].self_attn
        self.pool = MHATokenToKVPool(
            size=first_pool.size + 64,
            page_size=first_pool.page_size,
            dtype=first_pool.dtype,
            head_num=attn.num_kv_heads,
            head_dim=attn.head_dim,
            layer_num=len(second.layers),
            device=self.device,
            enable_memory_saver=False,
        )
        self.attention = SecondPagedAttention(
            self.pool, first_backend, attn, block_size, max_kv_len, use_graph
        )
        self.graph = None
        self.h1 = torch.zeros(
            (block_size, attn.hidden_size), dtype=first_pool.dtype, device=self.device
        )
        self.first_tokens = torch.zeros((1, block_size), dtype=torch.long, device=self.device)
        self.anchor = torch.zeros(1, dtype=torch.long, device=self.device)
        self.positions = torch.arange(block_size, dtype=torch.long, device=self.device)
        self.locations = torch.arange(1, block_size + 1, dtype=torch.long, device=self.device)
        self.slots = torch.arange(block_size, device=self.device)
        self.boundary = torch.zeros((), dtype=torch.long, device=self.device)
        self.mask_id = int(first.config.mask_token_id)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY, out_cache_loc=self.locations
        )
        self.probability = torch.ones(block_size, device=self.device)
