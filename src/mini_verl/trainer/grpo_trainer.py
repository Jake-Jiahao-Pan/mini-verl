from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Protocol, Sequence

import torch

from mini_verl.distributed import ZeROShardedAdamW
from mini_verl.kernels import triton_grpo_loss
from mini_verl.models import (
    ActorCausalLM,
    disable_lora_adapters,
    export_merged_hf_state_dict,
)
from mini_verl.rollout.lite_paged_worker import RolloutBatchStats


class RolloutWorkerLike(Protocol):
    def sync_weights_inplace(self, hf_state_dict: dict[str, torch.Tensor]) -> float: ...
    def sleep(self) -> None: ...
    def wake(self) -> None: ...
    def rollout_group(
        self,
        prompts_token_ids: list[list[int]],
        group_size: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        seed: int = 0,
    ) -> tuple[list[list[list[int]]], RolloutBatchStats]: ...


@dataclass
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 192
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_coef: float = 0.02
    entropy_coef: float = 0.0
    ppo_epochs: int = 1
    micro_batch_size: int = 4
    scale_by_std: bool = True
    logprob_chunk_size: int = 128
    use_fused_chunked_logprob: bool = True


@dataclass
class GRPOStepMetrics:
    step: int
    mean_reward: float
    exact_accuracy: float
    format_rate: float
    frac_zero_std_groups: float
    policy_loss: float
    mean_kl: float
    clip_frac: float
    mean_entropy: float
    mean_response_len: float
    grad_norm: float
    rollout_tok_s: float
    prefix_cache_hit_rate: float
    rollout_time_s: float
    reward_time_s: float
    logprob_time_s: float
    train_time_s: float
    sync_time_s: float
    peak_vram_mb: float


def compute_grpo_advantages(
    grouped_rewards: list[list[float]],
    scale_by_std: bool = True,
    eps: float = 1e-6,
) -> tuple[list[float], float]:
    """Compute group-relative GRPO advantages (returns flattened advantages and zero-std frac)."""
    flat_adv: list[float] = []
    zero_std_groups = 0

    for rewards in grouped_rewards:
        n = len(rewards)
        if n == 0:
            continue
        mean_r = sum(rewards) / float(n)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / float(max(1, n))
        std_r = var_r ** 0.5
        if std_r < 1e-8:
            zero_std_groups += 1
            flat_adv.extend([0.0] * n)
        elif scale_by_std:
            flat_adv.extend([(r - mean_r) / (std_r + eps) for r in rewards])
        else:
            flat_adv.extend([(r - mean_r) for r in rewards])

    frac_zero = zero_std_groups / float(max(1, len(grouped_rewards)))
    return flat_adv, frac_zero


def build_trajectory_batch(
    prompts: list[list[int]],
    responses: list[list[int]],
    advantages: list[float],
    pad_token_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pack prompts + generated responses into dense right-padded tensors for training."""
    total_seqs = len(prompts)
    seqs = [p + r for p, r in zip(prompts, responses)]
    max_len = max(len(s) for s in seqs)
    max_len = max(max_len, 2)

    input_ids = torch.full((total_seqs, max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((total_seqs, max_len), dtype=torch.long, device=device)
    labels = torch.full((total_seqs, max_len), -100, dtype=torch.long, device=device)
    adv_grid = torch.zeros((total_seqs, max_len - 1), dtype=torch.float32, device=device)

    for idx, (p, r, adv) in enumerate(zip(prompts, responses, advantages)):
        seq = p + r
        s_len = len(seq)
        p_len = len(p)
        input_ids[idx, :s_len] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[idx, :s_len] = 1
        if len(r) > 0:
            labels[idx, p_len:s_len] = torch.tensor(r, dtype=torch.long, device=device)
            adv_grid[idx, p_len - 1 : s_len - 1] = float(adv)

    resp_mask = (labels[:, 1:] != -100).to(torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "advantages": adv_grid,
        "response_mask": resp_mask,
    }


RewardScorer = Callable[[int, list[int], str], tuple[float, dict[str, Any]]]


class GRPOTrainer:
    """Colocated RLVR / GRPO trainer bridging ActorCausalLM, Triton kernels, and lite-paged-infer."""

    def __init__(
        self,
        actor: ActorCausalLM,
        optimizer: ZeROShardedAdamW | torch.optim.Optimizer,
        rollout_worker: RolloutWorkerLike,
        tokenizer: Any,
        config: GRPOConfig,
        rollout_dtype: torch.dtype | None = None,
        ref_actor: ActorCausalLM | None = None,
        has_lora_ref: bool = True,
    ) -> None:
        self.actor = actor
        self.optimizer = optimizer
        self.rollout_worker = rollout_worker
        self.tokenizer = tokenizer
        self.config = config
        self.device = next(actor.parameters()).device
        self.rollout_dtype = rollout_dtype
        self.ref_actor = ref_actor
        self.has_lora_ref = has_lora_ref

    @torch.no_grad()
    def _compute_batch_logprobs(
        self,
        model: ActorCausalLM,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        was_training = model.training
        model.eval()
        out_chunks: list[torch.Tensor] = []
        bsz = input_ids.shape[0]
        mb = max(1, self.config.micro_batch_size)
        for s0 in range(0, bsz, mb):
            s1 = min(s0 + mb, bsz)
            lp, _ = model.forward_log_probs(
                input_ids=input_ids[s0:s1],
                labels=labels[s0:s1],
                attention_mask=attention_mask[s0:s1],
                temperature=self.config.temperature if self.config.temperature > 0.0 else 1.0,
                chunk_size=self.config.logprob_chunk_size,
                use_fused_chunked=self.config.use_fused_chunked_logprob,
            )
            out_chunks.append(lp)
        if was_training:
            model.train()
        return torch.cat(out_chunks, dim=0)

    def train_step(
        self,
        step_idx: int,
        prompts_token_ids: list[list[int]],
        scorer: RewardScorer,
        seed: int = 0,
    ) -> GRPOStepMetrics:
        cfg = self.config
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

        # 1. Rollout G trajectories per prompt
        grouped_resps, r_stats = self.rollout_worker.rollout_group(
            prompts_token_ids=prompts_token_ids,
            group_size=cfg.group_size,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            seed=seed,
        )
        self.rollout_worker.sleep()

        # 2. Compute verifiable rewards and group-relative advantages
        t_rew0 = time.perf_counter()
        grouped_rewards: list[list[float]] = []
        flat_prompts: list[list[int]] = []
        flat_resps: list[list[int]] = []
        correct_cnt = 0
        format_cnt = 0
        tot_trajs = 0

        for p_idx, (prompt_ids, resp_group) in enumerate(zip(prompts_token_ids, grouped_resps)):
            g_rews: list[float] = []
            for resp_ids in resp_group:
                text = self.tokenizer.decode(resp_ids, skip_special_tokens=True)
                rew, meta = scorer(p_idx, resp_ids, text)
                g_rews.append(float(rew))
                correct_cnt += 1 if meta.get("correct", False) else 0
                format_cnt += 1 if meta.get("format_ok", False) else 0
                flat_prompts.append(prompt_ids)
                flat_resps.append(resp_ids)
                tot_trajs += 1
            grouped_rewards.append(g_rews)

        flat_adv, frac_zero_std = compute_grpo_advantages(
            grouped_rewards, scale_by_std=cfg.scale_by_std
        )
        reward_time_s = time.perf_counter() - t_rew0

        pad_id = (
            self.tokenizer.pad_token_id
            if getattr(self.tokenizer, "pad_token_id", None) is not None
            else self.actor.config.eos_token_id
        )
        batch = build_trajectory_batch(
            flat_prompts, flat_resps, flat_adv, pad_token_id=int(pad_id), device=self.device
        )

        # 3. Pre-compute old_logps & ref_logps (with 0 extra VRAM under LoRA)
        t_lp0 = time.perf_counter()
        old_logps = self._compute_batch_logprobs(
            self.actor, batch["input_ids"], batch["labels"], batch["attention_mask"]
        )
        if cfg.kl_coef > 0.0:
            if self.ref_actor is not None:
                ref_logps: torch.Tensor | None = self._compute_batch_logprobs(
                    self.ref_actor, batch["input_ids"], batch["labels"], batch["attention_mask"]
                )
            elif self.has_lora_ref:
                with disable_lora_adapters(self.actor):
                    ref_logps = self._compute_batch_logprobs(
                        self.actor, batch["input_ids"], batch["labels"], batch["attention_mask"]
                    )
            else:
                ref_logps = old_logps.detach()
        else:
            ref_logps = None
        logprob_time_s = time.perf_counter() - t_lp0

        # 4. Microbatched GRPO policy update using Triton forward/backward & ZeRO optimizer
        t_tr0 = time.perf_counter()
        self.actor.train()
        total_valid_tokens = max(float(batch["response_mask"].sum().item()), 1.0)
        bsz = batch["input_ids"].shape[0]
        mb = max(1, cfg.micro_batch_size)
        temp_eval = cfg.temperature if cfg.temperature > 0.0 else 1.0

        last_loss = 0.0
        last_kl = 0.0
        last_clip = 0.0
        last_ent = 0.0
        last_grad_norm = 0.0

        for _ep in range(cfg.ppo_epochs):
            self.optimizer.zero_grad()
            ep_loss = 0.0
            ep_kl_num = 0.0
            ep_clip_num = 0.0
            ep_ent_num = 0.0

            for s0 in range(0, bsz, mb):
                s1 = min(s0 + mb, bsz)
                m_slice = batch["response_mask"][s0:s1]
                mb_toks = float(m_slice.sum().item())
                if mb_toks <= 0.0:
                    continue

                cur_lp, cur_ent = self.actor.forward_log_probs(
                    input_ids=batch["input_ids"][s0:s1],
                    labels=batch["labels"][s0:s1],
                    attention_mask=batch["attention_mask"][s0:s1],
                    temperature=temp_eval,
                    chunk_size=cfg.logprob_chunk_size,
                    use_fused_chunked=cfg.use_fused_chunked_logprob,
                )
                grpo_loss, mb_kl, mb_clip = triton_grpo_loss(
                    logp=cur_lp,
                    old_logp=old_logps[s0:s1],
                    advantages=batch["advantages"][s0:s1],
                    mask=m_slice,
                    ref_logp=ref_logps[s0:s1] if ref_logps is not None else None,
                    clip_low=cfg.clip_low,
                    clip_high=cfg.clip_high,
                    kl_coef=cfg.kl_coef,
                    normalizer=total_valid_tokens,
                )
                ent_loss = (cur_ent * m_slice).sum() / total_valid_tokens
                total_mb_loss = grpo_loss - cfg.entropy_coef * ent_loss
                total_mb_loss.backward()

                ep_loss += float(grpo_loss.item())
                ep_kl_num += float(mb_kl.item()) * mb_toks
                ep_clip_num += float(mb_clip.item()) * mb_toks
                ep_ent_num += float((cur_ent.detach() * m_slice).sum().item())

            grad_norm = self.optimizer.step()
            last_grad_norm = float(grad_norm) if grad_norm is not None else 0.0
            last_loss = ep_loss
            last_kl = ep_kl_num / total_valid_tokens
            last_clip = ep_clip_num / total_valid_tokens
            last_ent = ep_ent_num / total_valid_tokens

        train_time_s = time.perf_counter() - t_tr0

        # 5. In-place sync merged weights back to lite-paged-infer rollout engine
        t_sy0 = time.perf_counter()
        merged_sd = export_merged_hf_state_dict(
            self.actor,
            target_dtype=self.rollout_dtype,
        )
        sync_time_s = self.rollout_worker.sync_weights_inplace(merged_sd)
        if sync_time_s == 0.0:
            sync_time_s = time.perf_counter() - t_sy0

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0

        flat_rews = [r for grp in grouped_rewards for r in grp]
        mean_r = sum(flat_rews) / float(max(1, len(flat_rews)))
        mean_resp_len = sum(len(r) for r in flat_resps) / float(max(1, len(flat_resps)))

        return GRPOStepMetrics(
            step=step_idx,
            mean_reward=mean_r,
            exact_accuracy=correct_cnt / float(max(1, tot_trajs)),
            format_rate=format_cnt / float(max(1, tot_trajs)),
            frac_zero_std_groups=frac_zero_std,
            policy_loss=last_loss,
            mean_kl=last_kl,
            clip_frac=last_clip,
            mean_entropy=last_ent,
            mean_response_len=mean_resp_len,
            grad_norm=last_grad_norm,
            rollout_tok_s=r_stats.throughput_tok_s,
            prefix_cache_hit_rate=r_stats.prefix_cache_hit_rate,
            rollout_time_s=r_stats.rollout_time_s,
            reward_time_s=reward_time_s,
            logprob_time_s=logprob_time_s,
            train_time_s=train_time_s,
            sync_time_s=sync_time_s,
            peak_vram_mb=peak_vram_mb,
        )
