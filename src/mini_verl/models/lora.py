from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper preserving fused inference weight export."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        adapter_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.enabled = True

        device = base_layer.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((rank, self.in_features), device=device, dtype=adapter_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, rank), device=device, dtype=adapter_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.enabled:
            return out
        x_a = x.to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_a, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight(self, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Compute merged W_eff = W_0 + (alpha / r) * (B @ A) for rollout weight sync."""
        base_w = self.base_layer.weight
        target_dtype = out_dtype if out_dtype is not None else base_w.dtype
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        return (base_w.float() + delta).to(dtype=target_dtype)


DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def inject_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS,
    adapter_dtype: torch.dtype = torch.float32,
) -> int:
    """Freeze base weights and replace matching nn.Linear projections with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced = 0
    for _mod_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(
                        child,
                        rank=rank,
                        alpha=alpha,
                        adapter_dtype=adapter_dtype,
                    ),
                )
                replaced += 1
    return replaced


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.enabled = enabled


@contextmanager
def disable_lora_adapters(model: nn.Module) -> Iterator[None]:
    """Temporarily disable LoRA adapters to evaluate frozen reference policy with 0 extra VRAM."""
    prev: list[tuple[LoRALinear, bool]] = []
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            prev.append((mod, mod.enabled))
            mod.enabled = False
    try:
        yield
    finally:
        for mod, state in prev:
            mod.enabled = state


@torch.no_grad()
def export_merged_hf_state_dict(
    model: nn.Module,
    target_device: torch.device | str | None = None,
    target_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Export standard HF state_dict keys (merging LoRA weights cleanly for rollout)."""
    sd: dict[str, torch.Tensor] = {}

    def _visit(prefix: str, mod: nn.Module) -> None:
        if isinstance(mod, LoRALinear):
            w = mod.merged_weight(out_dtype=target_dtype)
            if target_device is not None:
                w = w.to(device=target_device)
            sd[f"{prefix}.weight"] = w
            if mod.base_layer.bias is not None:
                b = mod.base_layer.bias.data
                if target_dtype is not None:
                    b = b.to(dtype=target_dtype)
                if target_device is not None:
                    b = b.to(device=target_device)
                sd[f"{prefix}.bias"] = b
            return

        for p_name, param in mod.named_parameters(recurse=False):
            key = f"{prefix}.{p_name}" if prefix else p_name
            t = param.data
            if target_dtype is not None:
                t = t.to(dtype=target_dtype)
            if target_device is not None:
                t = t.to(device=target_device)
            sd[key] = t

        for b_name, buf in mod.named_buffers(recurse=False):
            if b_name in ("cos_cached", "sin_cached", "inv_freq"):
                continue
            key = f"{prefix}.{b_name}" if prefix else b_name
            t = buf.data
            if target_dtype is not None and t.is_floating_point():
                t = t.to(dtype=target_dtype)
            if target_device is not None:
                t = t.to(device=target_device)
            sd[key] = t

        for child_name, child in mod.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            _visit(child_prefix, child)

    _visit("", model)
    return sd
