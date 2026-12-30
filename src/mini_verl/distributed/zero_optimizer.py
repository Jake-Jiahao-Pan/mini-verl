from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.distributed as dist


class ZeROShardedAdamW:
    """Zero-dependency ZeRO Stage-1 / Stage-2 sharded AdamW with optional Pinned CPU offload."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = 1.0,
        stage: int = 2,
        offload_to_cpu: bool = False,
        bucket_size_mb: float = 16.0,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        if stage not in (1, 2):
            raise ValueError(f"Unsupported ZeRO stage={stage}, expected 1 or 2")
        seen_ids: set[int] = set()
        self.params: list[torch.nn.Parameter] = []
        for p in params:
            if p.requires_grad and id(p) not in seen_ids:
                seen_ids.add(id(p))
                self.params.append(p)
        if not self.params:
            raise ValueError("ZeROShardedAdamW requires at least one trainable parameter")

        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = max_grad_norm
        self.stage = stage
        self.offload_to_cpu = offload_to_cpu
        self.bucket_elems = max(1024, int(bucket_size_mb * 1024 * 1024 / 4))
        self.pg = process_group

        if dist.is_available() and dist.is_initialized():
            self.world_size = dist.get_world_size(group=self.pg)
            self.rank = dist.get_rank(group=self.pg)
        else:
            self.world_size = 1
            self.rank = 0

        self.param_device = self.params[0].device
        self.total_numel = sum(p.numel() for p in self.params)
        self.shard_len = math.ceil(self.total_numel / self.world_size)
        self.padded_total = self.shard_len * self.world_size
        self.shard_start = self.rank * self.shard_len
        self.shard_end = self.shard_start + self.shard_len

        # Map global flattened [shard_start:shard_end] slices across parameters cleanly.
        self._param_spans: list[tuple[torch.nn.Parameter, int, int]] = []
        cursor = 0
        for p in self.params:
            n = p.numel()
            self._param_spans.append((p, cursor, cursor + n))
            cursor += n

        state_dev = torch.device("cpu") if offload_to_cpu else self.param_device
        use_pin = offload_to_cpu and self.param_device.type == "cuda"
        self.master_shard = self._alloc_state(self.shard_len, state_dev, use_pin)
        self.exp_avg = torch.zeros_like(self.master_shard)
        self.exp_avg_sq = torch.zeros_like(self.master_shard)

        # Populate initial FP32 master parameters for our rank's shard slice.
        self._copy_params_to_master_shard()

        self.step_count = 0
        self.comm_bytes_last_step = 0

    @staticmethod
    def _alloc_state(numel: int, device: torch.device, pin: bool) -> torch.Tensor:
        if pin:
            try:
                return torch.zeros((numel,), device="cpu", dtype=torch.float32, pin_memory=True)
            except RuntimeError:
                pass
        return torch.zeros((numel,), device=device, dtype=torch.float32)

    @torch.no_grad()
    def _copy_params_to_master_shard(self) -> None:
        self.master_shard.zero_()
        for p, g_start, g_end in self._param_spans:
            ov_start = max(g_start, self.shard_start)
            ov_end = min(g_end, self.shard_end)
            if ov_start < ov_end:
                p_off0 = ov_start - g_start
                p_off1 = ov_end - g_start
                s_off0 = ov_start - self.shard_start
                s_off1 = ov_end - self.shard_start
                src_slice = p.data.view(-1)[p_off0:p_off1].to(dtype=torch.float32)
                self.master_shard[s_off0:s_off1].copy_(src_slice)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def optimizer_state_bytes(self) -> tuple[int, int]:
        """Return (gpu_state_bytes, cpu_state_bytes) held by this rank."""
        total = (
            self.master_shard.numel() + self.exp_avg.numel() + self.exp_avg_sq.numel()
        ) * 4
        if self.master_shard.device.type == "cuda":
            return total, 0
        return 0, total

    @torch.no_grad()
    def _gather_flat_grad(self) -> torch.Tensor:
        flat = torch.zeros((self.padded_total,), device=self.param_device, dtype=torch.float32)
        for p, g_start, g_end in self._param_spans:
            if p.grad is not None:
                flat[g_start:g_end].copy_(p.grad.view(-1).to(dtype=torch.float32))
        return flat

    @torch.no_grad()
    def step(self) -> float | None:
        """Synchronize gradients (ZeRO-1/2), update owned shard, and broadcast updated weights."""
        self.comm_bytes_last_step = 0
        flat_grad = self._gather_flat_grad()

        if self.world_size > 1:
            if self.stage == 1:
                for b0 in range(0, self.padded_total, self.bucket_elems):
                    b1 = min(b0 + self.bucket_elems, self.padded_total)
                    dist.all_reduce(flat_grad[b0:b1], op=dist.ReduceOp.AVG, group=self.pg)
                    self.comm_bytes_last_step += 2 * (b1 - b0) * 4
                local_grad = flat_grad[self.shard_start : self.shard_end].clone()
                del flat_grad
            else:
                # ZeRO-2: reduce-scatter gradient chunks so each rank keeps ONLY its owned shard.
                if self.param_device.type == "cpu":
                    local_grad = torch.empty((self.shard_len,), device="cpu", dtype=torch.float32)
                    chunks = [
                        flat_grad[r * self.shard_len : (r + 1) * self.shard_len].contiguous()
                        for r in range(self.world_size)
                    ]
                    dist.reduce_scatter(
                        local_grad, chunks, op=dist.ReduceOp.SUM, group=self.pg
                    )
                    local_grad.div_(float(self.world_size))
                else:
                    local_grad = torch.empty(
                        (self.shard_len,), device=self.param_device, dtype=torch.float32
                    )
                    dist.reduce_scatter_tensor(
                        local_grad, flat_grad, op=dist.ReduceOp.AVG, group=self.pg
                    )
                self.comm_bytes_last_step += (self.padded_total - self.shard_len) * 4
                del flat_grad
                # Free per-parameter grads immediately after shard reduce-scatter (ZeRO-2 behavior).
                self.zero_grad(set_to_none=True)
        else:
            local_grad = flat_grad[self.shard_start : self.shard_end]

        # Global gradient L2 norm across all shards.
        local_sq = local_grad.pow(2).sum()
        if self.world_size > 1:
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=self.pg)
            self.comm_bytes_last_step += 8
        total_norm = float(local_sq.sqrt().item())

        if self.max_grad_norm is not None and total_norm > self.max_grad_norm and total_norm > 0.0:
            clip_coef = self.max_grad_norm / (total_norm + 1e-6)
            local_grad.mul_(clip_coef)

        # AdamW update on this rank's shard (computed in CPU if offloaded, else on GPU).
        self.step_count += 1
        grad_dev = (
            local_grad.to(device=self.master_shard.device)
            if local_grad.device != self.master_shard.device
            else local_grad
        )

        if self.weight_decay != 0.0:
            self.master_shard.mul_(1.0 - self.lr * self.weight_decay)
        self.exp_avg.mul_(self.beta1).add_(grad_dev, alpha=1.0 - self.beta1)
        self.exp_avg_sq.mul_(self.beta2).addcmul_(grad_dev, grad_dev, value=1.0 - self.beta2)

        bias_c1 = 1.0 - (self.beta1 ** self.step_count)
        bias_c2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bias_c1
        denom = (self.exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(self.eps)
        self.master_shard.addcdiv_(self.exp_avg, denom, value=-step_size)

        local_updated = (
            self.master_shard.to(device=self.param_device, non_blocking=True)
            if self.master_shard.device != self.param_device
            else self.master_shard
        )

        if self.world_size > 1:
            gathered = torch.empty((self.padded_total,), device=self.param_device, dtype=torch.float32)
            if self.param_device.type == "cpu":
                out_chunks = [
                    gathered[r * self.shard_len : (r + 1) * self.shard_len]
                    for r in range(self.world_size)
                ]
                dist.all_gather(out_chunks, local_updated.contiguous(), group=self.pg)
            else:
                dist.all_gather_into_tensor(gathered, local_updated.contiguous(), group=self.pg)
            self.comm_bytes_last_step += (self.padded_total - self.shard_len) * 4

            for p, g_start, g_end in self._param_spans:
                p.data.view(-1).copy_(gathered[g_start:g_end].to(dtype=p.dtype))
        else:
            for p, g_start, g_end in self._param_spans:
                p.data.view(-1).copy_(local_updated[g_start:g_end].to(dtype=p.dtype))

        return total_norm
