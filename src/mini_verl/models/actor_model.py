from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mini_verl.kernels import (
    TRITON_AVAILABLE,
    triton_chunked_log_probs,
    triton_rms_norm,
    triton_rope,
    triton_swiglu,
)


@dataclass
class TransformerConfig:
    """Architecture config compatible with HuggingFace Llama / Qwen2 checkpoints."""

    vocab_size: int = 32000
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    head_dim: int | None = None

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def tiny_test(cls) -> "TransformerConfig":
        return cls(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=True,
            attention_bias=False,
            bos_token_id=1,
            eos_token_id=2,
        )

    @classmethod
    def from_hf_json(cls, path: str | Path) -> "TransformerConfig":
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        model_type = data.get("model_type", "llama")
        default_bias = model_type in {"qwen2", "qwen3"}
        eos = data.get("eos_token_id", 2)
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data.get("num_key_value_heads", data["num_attention_heads"])),
            max_position_embeddings=int(data.get("max_position_embeddings", 4096)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 10000.0)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            attention_bias=bool(data.get("attention_bias", default_bias)),
            bos_token_id=int(data.get("bos_token_id", 1) or 1),
            eos_token_id=int(eos),
            head_dim=data.get("head_dim"),
        )


class TrainableRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, use_triton: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.use_triton = use_triton

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and TRITON_AVAILABLE and x.is_cuda:
            return triton_rms_norm(x, self.weight, self.eps)
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryCache(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 4096,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(min(max_position_embeddings, 8192), device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_cached = seq_len

    def get_cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
        if max_pos > self.max_cached or self.cos_cached.device != position_ids.device:
            self._build_cache(max(max_pos, self.max_cached), device=position_ids.device)
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


class TrainableSwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, use_triton: bool = True) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.use_triton = use_triton

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        act = triton_swiglu(g, u) if (self.use_triton and TRITON_AVAILABLE and x.is_cuda) else F.silu(g) * u
        return self.down_proj(act)


class TrainableCausalAttention(nn.Module):
    def __init__(self, config: TransformerConfig, use_triton: bool = True) -> None:
        super().__init__()
        assert config.head_dim is not None
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_triton = use_triton

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.use_triton and TRITON_AVAILABLE and hidden_states.is_cuda:
            q, k = triton_rope(q, k, cos, sin)
        else:
            c = cos.to(q.dtype).unsqueeze(-2)
            s = sin.to(q.dtype).unsqueeze(-2)
            q1, q2 = q.chunk(2, dim=-1)
            k1, k2 = k.chunk(2, dim=-1)
            q = q * c + torch.cat((-q2, q1), dim=-1) * s
            k = k * c + torch.cat((-k2, k1), dim=-1) * s

        q_t = q.transpose(1, 2)  # [B, H_q, S, D]
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        if self.num_kv_groups > 1:
            k_t = k_t[:, :, None, :, :].expand(
                bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim
            ).reshape(bsz, self.num_heads, seq_len, self.head_dim)
            v_t = v_t[:, :, None, :, :].expand(
                bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim
            ).reshape(bsz, self.num_heads, seq_len, self.head_dim)

        if attn_mask is None:
            attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, scale=self.scale)
        else:
            attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=self.scale)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn)


class TrainableDecoderLayer(nn.Module):
    def __init__(self, config: TransformerConfig, use_triton: bool = True) -> None:
        super().__init__()
        self.input_layernorm = TrainableRMSNorm(config.hidden_size, eps=config.rms_norm_eps, use_triton=use_triton)
        self.self_attn = TrainableCausalAttention(config, use_triton=use_triton)
        self.post_attention_layernorm = TrainableRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, use_triton=use_triton
        )
        self.mlp = TrainableSwiGLU(config.hidden_size, config.intermediate_size, use_triton=use_triton)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), cos, sin, attn_mask)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class TrainableDecoderBackbone(nn.Module):
    def __init__(self, config: TransformerConfig, use_triton: bool = True) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TrainableDecoderLayer(config, use_triton=use_triton) for _ in range(config.num_hidden_layers)]
        )
        self.norm = TrainableRMSNorm(config.hidden_size, eps=config.rms_norm_eps, use_triton=use_triton)
        assert config.head_dim is not None
        self.rotary_emb = RotaryCache(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        self.gradient_checkpointing = False

    def set_use_triton(self, enabled: bool) -> None:
        for mod in self.modules():
            if hasattr(mod, "use_triton"):
                mod.use_triton = enabled  # type: ignore[attr-defined]


class ActorCausalLM(nn.Module):
    """Trainable Causal LM with Triton backward ops, activation checkpointing & chunked logp."""

    def __init__(
        self,
        config: TransformerConfig,
        use_triton_kernels: bool = True,
        gradient_checkpointing: bool = False,
        lm_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.config = config
        self.use_triton_kernels = use_triton_kernels
        self.lm_chunk_size = lm_chunk_size
        self.model = TrainableDecoderBackbone(config, use_triton=use_triton_kernels)
        self.model.gradient_checkpointing = gradient_checkpointing
        if config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device="meta")
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.model.gradient_checkpointing = enabled

    def set_use_triton_kernels(self, enabled: bool) -> None:
        self.use_triton_kernels = enabled
        self.model.set_use_triton(enabled)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            if attention_mask is not None:
                pos = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            else:
                pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        else:
            pos = position_ids

        cos, sin = self.model.rotary_emb.get_cos_sin(pos)
        attn_mask: torch.Tensor | None = None
        if attention_mask is not None:
            causal = torch.tril(
                torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
            ).unsqueeze(0).unsqueeze(0)
            key_valid = attention_mask.to(torch.bool)[:, None, None, :]
            comb = causal & key_valid
            # Ensure masked padding query rows still attend safely without NaN in SDPA.
            has_any = comb.any(dim=-1, keepdim=True)
            attn_mask = torch.where(has_any, comb, torch.ones_like(comb))

        hidden = self.model.embed_tokens(input_ids)
        use_ckpt = self.model.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.model.layers:
            if use_ckpt:
                hidden = torch_checkpoint(
                    layer, hidden, cos, sin, attn_mask, use_reentrant=False
                )
            else:
                hidden = layer(hidden, cos, sin, attn_mask)
        return self.model.norm(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dense logits forward (useful for parity checks and small synthetic tests)."""
        hidden = self.forward_hidden(input_ids, attention_mask=attention_mask, position_ids=position_ids)
        return F.linear(hidden, self.lm_head.weight)

    def forward_log_probs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
        chunk_size: int | None = None,
        use_fused_chunked: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute shifted next-token (logp, entropy) of shape [B, S-1]."""
        hidden = self.forward_hidden(input_ids, attention_mask=attention_mask)
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = (labels[:, 1:] if labels is not None else input_ids[:, 1:]).contiguous()

        c_sz = chunk_size if chunk_size is not None else self.lm_chunk_size
        if use_fused_chunked:
            return triton_chunked_log_probs(
                shift_hidden,
                self.lm_head.weight,
                shift_labels,
                temperature=temperature,
                chunk_size=c_sz,
            )

        logits = F.linear(shift_hidden, self.lm_head.weight).float() / max(temperature, 1e-6)
        lsm = F.log_softmax(logits, dim=-1)
        probs = lsm.exp()
        safe_tgt = shift_labels.clamp_min(0)
        raw_lp = torch.gather(lsm, -1, safe_tgt.unsqueeze(-1)).squeeze(-1)
        raw_ent = -(probs * lsm).sum(dim=-1)
        valid = shift_labels >= 0
        zeros = torch.zeros_like(raw_lp)
        return torch.where(valid, raw_lp, zeros), torch.where(valid, raw_ent, zeros)

    @classmethod
    def from_random(
        cls,
        config: TransformerConfig,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 42,
        use_triton_kernels: bool = True,
        gradient_checkpointing: bool = False,
    ) -> "ActorCausalLM":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        model = cls(
            config,
            use_triton_kernels=use_triton_kernels,
            gradient_checkpointing=gradient_checkpointing,
        )
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "norm.weight" in name or "layernorm.weight" in name:
                    param.fill_(1.0)
                elif name.endswith(".bias"):
                    param.zero_()
                else:
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.02)
            if config.tie_word_embeddings:
                model.lm_head.weight = model.model.embed_tokens.weight
        return model.to(device=device, dtype=dtype)


def load_hf_actor_model(
    model_dir: str | Path,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    use_triton_kernels: bool = True,
    gradient_checkpointing: bool = True,
    lm_chunk_size: int = 128,
) -> ActorCausalLM:
    """Load HF safetensors directly onto device via meta init & 16K-row chunked casting."""
    from safetensors.torch import safe_open

    model_path = Path(model_dir)
    config = TransformerConfig.from_hf_json(model_path / "config.json")
    target_device = torch.device(device)
    files = sorted(model_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    with torch.device("meta"):
        model = ActorCausalLM(
            config,
            use_triton_kernels=use_triton_kernels,
            gradient_checkpointing=gradient_checkpointing,
            lm_chunk_size=lm_chunk_size,
        )

    state_dict: dict[str, torch.Tensor] = {}
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                if (
                    tensor.dtype != dtype
                    and target_device.type == "cuda"
                    and tensor.ndim >= 2
                    and tensor.shape[0] > 16384
                ):
                    dst = torch.empty(tensor.shape, device=target_device, dtype=dtype)
                    for r0 in range(0, tensor.shape[0], 16384):
                        r1 = min(r0 + 16384, tensor.shape[0])
                        dst[r0:r1].copy_(tensor[r0:r1].to(dtype=dtype))
                    tensor = dst
                elif tensor.dtype != dtype:
                    tensor = tensor.to(dtype=dtype).to(device=target_device)
                elif tensor.device != target_device:
                    tensor = tensor.to(device=target_device)
                state_dict[key] = tensor

    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state_dict, strict=True, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    assert config.head_dim is not None
    model.model.rotary_emb = RotaryCache(
        head_dim=config.head_dim,
        max_position_embeddings=config.max_position_embeddings,
        base=config.rope_theta,
    ).to(device=target_device)

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model
