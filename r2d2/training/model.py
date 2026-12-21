"""Trainable Qwen3-4B block drafters. The target owns token embeddings and the LM head."""

import json
from copy import deepcopy

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

WIDTH = 16
LAYERS = [1, 9, 17, 25, 33]
MASK = 151669


def first_config(target):
    if (target.model_type, target.hidden_size, target.num_hidden_layers, target.vocab_size) != (
        "qwen3",
        2560,
        36,
        151936,
    ):
        raise ValueError("Expected the Qwen3-4B base architecture")
    settings = dict(
        projector_type="dspark",
        attention_mode="gqa",
        markov_rank=256,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_alpha=1.0,
        confidence_head_with_markov=True,
        mask_token_id=MASK,
        target_layer_ids=LAYERS,
    )
    return dict(
        architectures=["Qwen3DSparkModel"],
        model_type="qwen3",
        dtype="bfloat16",
        layer_types=["full_attention"] * 5,
        num_hidden_layers=5,
        num_target_layers=36,
        block_size=WIDTH,
        attention_bias=False,
        attention_dropout=0.0,
        head_dim=128,
        hidden_act="silu",
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        max_position_embeddings=target.max_position_embeddings,
        max_window_layers=5,
        vocab_size=151936,
        draft_vocab_size=151936,
        bos_token_id=target.bos_token_id,
        eos_token_id=target.eos_token_id,
        tie_word_embeddings=False,
        use_cache=True,
        sliding_window=None,
        use_sliding_window=False,
        rope_theta=1e6,
        rope_parameters=dict(rope_type="default", rope_theta=1e6),
        dflash_config=settings,
        **{
            k: settings[k]
            for k in (
                "target_layer_ids",
                "mask_token_id",
                "markov_rank",
                "markov_head_type",
                "enable_confidence_head",
                "confidence_head_with_markov",
            )
        },
    )


def load_first(path, cfg, device):
    other = json.loads((path / "config.json").read_text())
    for k in (
        "hidden_size",
        "intermediate_size",
        "block_size",
        "num_hidden_layers",
        "vocab_size",
        "num_key_value_heads",
    ):
        if other.get(k) != cfg[k]:
            raise ValueError(f"Incompatible First setting: {k}")
    first = First(cfg)
    with safe_open(path / "model.safetensors", framework="pt") as f:
        state = {
            k: f.get_tensor(k) for k in f.keys() if k not in ("embed_tokens.weight", "lm_head.weight")
        }
    first.load_state_dict(state, strict=True)
    return first.to(device=device, dtype=torch.bfloat16).requires_grad_(False).eval()


def export(module, cfg, folder, target, first_path=None):
    from ..inference.second_asset import FORMAT

    folder.mkdir(parents=True, exist_ok=True)
    weights = {
        k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        for k, v in module.state_dict().items()
    }
    if isinstance(module, First):
        weights.update(
            {
                "embed_tokens.weight": target.model.embed_tokens.weight.detach().cpu(),
                "lm_head.weight": target.lm_head.weight.detach().cpu(),
            }
        )
        config = cfg
    else:
        config = {
            k: cfg[k]
            for k in (
                "hidden_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "block_size",
                "rms_norm_eps",
                "target_layer_ids",
                "vocab_size",
                "mask_token_id",
                "rope_parameters",
                "intermediate_size",
            )
        }
        config.update(
            architectures=["Qwen3SecondDrafter"],
            model_type="qwen3_second_drafter",
            second_drafter_format=FORMAT,
            first_drafter_config=cfg,
            first_drafter_model_id=first_path.name,
            dtype="bfloat16",
            layer_types=["full_attention"] * 3,
            num_hidden_layers=3,
            attention="dynamic_clean",
            source_layers_0based=[0, 2, 4],
            adapter_diagonal_init=1.0,
            requires_first_token_probabilities=True,
            first_token_probability_source="full_self_fed_first_markov_emitted_token_softmax",
            input_fusion="fixed:condition_embedding;repair:p*h1+(1-p)*linear(rms(condition_embedding))",
            output_fusion="final_rmsnorm_second_hidden_direct_on_repair",
        )
    tmp = folder / "weights.tmp"
    save_file(weights, tmp, metadata={"format": "pt"})
    tmp.replace(folder / "model.safetensors")
    tmp = folder / "config.tmp"
    tmp.write_text(json.dumps(config, indent=2) + "\n")
    tmp.replace(folder / "config.json")


class RMSNorm(nn.Module):
    """Normalize in FP32 and cast back before the learned scale, as in Qwen3."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        h = x.float()
        inverse = torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        return self.weight * (h * inverse).to(x.dtype)


def attention_mask(anchors, context_len, fixed, valid):
    """Each block sees only earlier target history and its own allowed draft keys."""
    n, w = valid.shape
    index = torch.arange(n * w, device=anchors.device) // w
    history = torch.arange(context_len, device=anchors.device)[None, :] < anchors[index, None]
    same = index[:, None] == index[None, :]
    f = fixed.flatten()
    v = valid.flatten()
    block = same & (~f[:, None] | f[None, :]) & v[None, :]
    return (torch.cat((history, block), dim=-1) & v[:, None])[None, None]


def rope(positions, d, theta):
    freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=positions.device, dtype=torch.float32) / d))
    phase = (positions.float()[:, None] * freq).repeat(1, 2)
    return phase.cos(), phase.sin()


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-b, a), -1) * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c["hidden_size"]
        self.d = d = c["head_dim"]
        self.q_proj = nn.Linear(h, d * c["num_attention_heads"], bias=False)
        self.k_proj = nn.Linear(h, d * c["num_key_value_heads"], bias=False)
        self.v_proj = nn.Linear(h, d * c["num_key_value_heads"], bias=False)
        self.o_proj = nn.Linear(d * c["num_attention_heads"], h, bias=False)
        self.q_norm = RMSNorm(d)
        self.k_norm = RMSNorm(d)

    def forward(self, x, context, angles, mask):
        def split(x):
            return x.view(len(x), -1, self.d).transpose(0, 1).unsqueeze(0)

        # Context has already been normalized by the First projector.
        def project(layer):
            return split(torch.cat((layer(context), layer(x)), dim=0))

        cos, sin = angles
        q = rotate(self.q_norm(split(self.q_proj(x))), cos[-len(x) :], sin[-len(x) :])
        k = rotate(self.k_norm(project(self.k_proj)), cos, sin)
        v = project(self.v_proj)
        groups = q.size(1) // k.size(1)
        y = F.scaled_dot_product_attention(
            q.to(v.dtype),
            k.to(v.dtype).repeat_interleave(groups, 1),
            v.repeat_interleave(groups, 1),
            attn_mask=mask,
            is_causal=False,
        )
        return self.o_proj(y[0].transpose(0, 1).reshape(len(x), -1))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, m = c["hidden_size"], c["intermediate_size"]
        self.input_layernorm = RMSNorm(h)
        self.post_attention_layernorm = RMSNorm(h)
        self.self_attn = Attention(c)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(h, m, bias=False)
        self.mlp.gate_proj = nn.Linear(h, m, bias=False)
        self.mlp.down_proj = nn.Linear(m, h, bias=False)

    def forward(self, x, context, angles, mask):
        x = x + self.self_attn(self.input_layernorm(x), context, angles, mask)
        y = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(y)) * self.mlp.up_proj(y))


class First(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, v, r = c["hidden_size"], c["vocab_size"], c["markov_rank"]
        self.fc = nn.Linear(len(c["target_layer_ids"]) * h, h, bias=False)
        self.hidden_norm = RMSNorm(h)
        self.layers = nn.ModuleList([Layer(c) for _ in range(5)])
        self.norm = RMSNorm(h)
        self.markov_head = nn.Module()
        self.markov_head.markov_w1 = nn.Embedding(v, r)
        self.markov_head.markov_w2 = nn.Linear(r, v, bias=False)
        self.confidence_head = nn.Module()
        self.confidence_head.proj = nn.Linear(h + r, 1)
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, noise, features, angles, mask):
        context = self.hidden_norm(self.fc(features))
        x = noise.flatten(0, 1)
        for layer in self.layers:
            x = layer(x, context, angles, mask)
        return self.norm(x).view_as(noise), context

    def logits(self, head, h, previous):
        prev = self.markov_head.markov_w1(previous)
        return head(h) + self.markov_head.markov_w2(prev)

    @torch.no_grad()
    def propose(self, head, h, anchor):
        base = head(h)
        ids, probs = [], []
        previous = anchor
        for row in base.unbind(1):
            logits = row + self.markov_head.markov_w2(self.markov_head.markov_w1(previous))
            prob, previous = logits.float().softmax(-1).max(-1)
            ids.append(previous)
            probs.append(prob)
        return torch.stack(ids, 1), torch.stack(probs, 1)


class Second(nn.Module):
    def __init__(self, first):
        super().__init__()
        h = first.fc.out_features
        self.layers = nn.ModuleList([deepcopy(first.layers[i]) for i in (0, 2, 4)])
        self.final_norm = deepcopy(first.norm)
        self.condition_adapter = nn.Module()
        self.condition_adapter.norm = RMSNorm(h)
        self.condition_adapter.proj = nn.Linear(h, h, bias=False)
        nn.init.eye_(self.condition_adapter.proj.weight)
        self.requires_grad_(True)

    def fuse(self, h1, probabilities, condition, fixed):
        p = probabilities[..., None].to(h1.dtype)
        alternative = self.condition_adapter.proj(self.condition_adapter.norm(condition))
        return torch.where(fixed[..., None], condition, p * h1 + (1 - p) * alternative)

    def forward(self, h1, p, condition, fixed, context, angles, mask):
        x = self.fuse(h1, p, condition, fixed).flatten(0, 1)
        for layer in self.layers:
            x = layer(x, context, angles, mask)
        return self.final_norm(x).view_as(h1)
