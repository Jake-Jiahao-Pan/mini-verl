from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from mini_verl.distributed import ZeROShardedAdamW
from mini_verl.models import (
    ActorCausalLM,
    export_merged_hf_state_dict,
    inject_lora,
    load_hf_actor_model,
)
from mini_verl.rewards import generate_countdown_dataset, score_countdown_completion
from mini_verl.rollout import LitePagedRolloutWorker
from mini_verl.trainer import GRPOConfig, GRPOTrainer


def _format_countdown_prompt(tokenizer, nums: list[int], target: int) -> list[int]:
    messages = [
        {
            "role": "system",
            "content": (
                "You solve arithmetic countdown puzzles. Think step by step inside "
                "<think>...</think> and output ONLY your final mathematical expression inside "
                "<answer>...</answer>, using each given integer at most once."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Target: {target}\nAvailable numbers: {nums}\n"
                "Show your reasoning briefly in <think>...</think> and final expression in <answer>...</answer>."
            ),
        },
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return list(tokenizer.encode(text, add_special_tokens=False))


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def bench_stage_breakdown_and_apc(model_dir: str, tokenizer) -> tuple[dict, list[dict]]:
    """Measure 1-step GRPO 5-stage breakdown + Flat vs Leader-Warmed APC group rollout."""
    _clear_cuda()
    problems = generate_countdown_dataset(8, num_operands=3, seed=11)
    prompt_ids_4 = [_format_countdown_prompt(tokenizer, p.nums, p.target) for p in problems[:4]]

    actor = load_hf_actor_model(
        model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        use_triton_kernels=True,
        gradient_checkpointing=True,
        lm_chunk_size=128,
    )
    inject_lora(actor, rank=16, alpha=32.0)
    opt = ZeROShardedAdamW(actor.parameters(), lr=2e-5, stage=2, offload_to_cpu=False)

    worker = LitePagedRolloutWorker(
        model_dir,
        num_blocks=512,
        block_size=16,
        max_num_seqs=32,
        max_num_batched_tokens=2048,
        weight_quant="int8",
        kv_quant="none",
        use_cuda_graph=True,
        colocate_sleep=False,
        device="cuda",
        dtype=torch.float16,
    )
    trainer = GRPOTrainer(
        actor=actor,
        optimizer=opt,
        rollout_worker=worker,
        tokenizer=tokenizer,
        config=GRPOConfig(
            group_size=4,
            max_new_tokens=96,
            temperature=0.8,
            clip_low=0.2,
            clip_high=0.28,
            kl_coef=0.02,
            micro_batch_size=4,
            logprob_chunk_size=128,
            use_fused_chunked_logprob=True,
        ),
        rollout_dtype=torch.float16,
        has_lora_ref=True,
    )

    def _scorer(p_i: int, _r: list[int], text: str):
        prob = problems[p_i]
        return score_countdown_completion(text, prob.nums, prob.target)

    # Warmup 1 full GRPO step (JIT/CUDA Graph/allocator stabilization)
    _ = trainer.train_step(0, prompt_ids_4[:2], _scorer, seed=10)
    _clear_cuda()

    t0 = time.perf_counter()
    m = trainer.train_step(1, prompt_ids_4, _scorer, seed=100)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    merge_overhead_s = max(
        0.0,
        wall_s
        - (
            m.rollout_time_s
            + m.reward_time_s
            + m.logprob_time_s
            + m.train_time_s
            + m.sync_time_s
        ),
    )

    stage_res = {
        "prompts": len(prompt_ids_4),
        "group_size": 4,
        "max_new_tokens": 96,
        "rollout_s": round(m.rollout_time_s, 4),
        "reward_s": round(m.reward_time_s, 4),
        "logprob_s": round(m.logprob_time_s, 4),
        "train_s": round(m.train_time_s, 4),
        "inplace_w8_sync_s": round(m.sync_time_s, 4),
        "lora_merge_overhead_s": round(merge_overhead_s, 4),
        "total_step_s": round(wall_s, 4),
        "rollout_tok_s": round(m.rollout_tok_s, 1),
        "prefix_cache_hit_rate": round(m.prefix_cache_hit_rate, 4),
        "peak_vram_mb": round(m.peak_vram_mb, 1),
    }
    print(f"[GRPO 1-Step Breakdown] {stage_res}", flush=True)

    # Clean up actor before isolating rollout APC ablation cleanly
    del trainer, opt, actor
    _clear_cuda()

    # Warmup rollout worker for clean APC measurement
    _, _ = worker.rollout_group(
        prompt_ids_4[:2],
        group_size=4,
        max_new_tokens=64,
        temperature=0.8,
        seed=201,
        leader_prefix_warm=True,
    )

    apc_rows: list[dict] = []
    for gsz in (4, 8):
        _, st_flat = worker.rollout_group(
            prompt_ids_4,
            group_size=gsz,
            max_new_tokens=96,
            temperature=0.8,
            seed=300 + gsz,
            leader_prefix_warm=False,
        )
        _, st_warm = worker.rollout_group(
            prompt_ids_4,
            group_size=gsz,
            max_new_tokens=96,
            temperature=0.8,
            seed=300 + gsz,
            leader_prefix_warm=True,
        )
        rec = {
            "prompts": len(prompt_ids_4),
            "prompt_len_tokens": int(sum(len(p) for p in prompt_ids_4) / len(prompt_ids_4)),
            "group_size": gsz,
            "total_seqs": len(prompt_ids_4) * gsz,
            "flat_time_s": round(st_flat.rollout_time_s, 4),
            "flat_tok_s": round(st_flat.throughput_tok_s, 1),
            "flat_apc_hit_rate": round(st_flat.prefix_cache_hit_rate, 4),
            "leader_warm_time_s": round(st_warm.rollout_time_s, 4),
            "leader_warm_tok_s": round(st_warm.throughput_tok_s, 1),
            "leader_warm_apc_hit_rate": round(st_warm.prefix_cache_hit_rate, 4),
            "throughput_speedup": round(st_warm.throughput_tok_s / max(st_flat.throughput_tok_s, 1e-6), 3),
            "latency_speedup": round(st_flat.rollout_time_s / max(st_warm.rollout_time_s, 1e-6), 3),
        }
        apc_rows.append(rec)
        print(f"[APC Rollout G={gsz}] {rec}", flush=True)

    worker.close()
    del worker
    _clear_cuda()
    return stage_res, apc_rows


def _make_fixed_batch(vocab_size: int, bsz: int = 8, seq_len: int = 256) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(77)
    input_ids = torch.randint(10, vocab_size - 10, (bsz, seq_len), device="cuda", generator=g)
    attn_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :96] = -100
    old_lp = torch.zeros((bsz, seq_len - 1), device="cuda", dtype=torch.float32)
    adv = torch.randn((bsz, seq_len - 1), device="cuda", dtype=torch.float32)
    mask = (labels[:, 1:] != -100).float()
    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "labels": labels,
        "old_logp": old_lp,
        "advantages": adv,
        "mask": mask,
    }


_VRAM_CONFIGS = [
    ("1. Naive PyTorch LoRA (No Ckpt + Full Logits + FP16 Rollout)", False, False, True, False, "none", False),
    ("2. + Triton Ckpt & Chunked LogProb (FP16 Rollout)", True, True, True, False, "none", False),
    ("3. + W8A16 Rollout + ZeRO-2 CPU Offload", True, True, True, True, "int8", False),
    ("4. + W8A16 Rollout Sleep/Wake Colocation", True, True, True, True, "int8", True),
]


def _run_single_vram_config(cfg_idx: int, model_dir: str) -> dict:
    label, ckpt, chunked, use_lora, cpu_offload, wq, sleep_mode = _VRAM_CONFIGS[cfg_idx]
    _clear_cuda()
    oom = False
    peak_mb = 0.0
    worker = None
    actor = None
    opt = None
    try:
        worker = LitePagedRolloutWorker(
            model_dir,
            num_blocks=256,
            block_size=16,
            max_num_seqs=16,
            max_num_batched_tokens=1024,
            weight_quant=wq,
            kv_quant="none",
            use_cuda_graph=True,
            colocate_sleep=sleep_mode,
            device="cuda",
            dtype=torch.float16,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Phase 1: Rollout 16 trajectories (4 prompts x G=4)
        dummy_p = [[100, 200, 300, 400] * 12] * 4
        _, _ = worker.rollout_group(dummy_p, group_size=4, max_new_tokens=32, seed=42)
        if sleep_mode:
            worker.sleep()

        # Phase 2: Actor + LoRA + ZeRO-2 + Micro-batched GRPO backward + Opt step
        actor = load_hf_actor_model(
            model_dir,
            device="cuda",
            dtype=torch.bfloat16,
            use_triton_kernels=chunked,
            gradient_checkpointing=ckpt,
            lm_chunk_size=128,
        )
        if use_lora:
            inject_lora(actor, rank=16, alpha=32.0)

        opt = ZeROShardedAdamW(
            actor.parameters(),
            lr=1e-5,
            stage=2,
            offload_to_cpu=cpu_offload,
        )

        batch = _make_fixed_batch(actor.config.vocab_size, bsz=8, seq_len=256)
        mb = 4
        opt.zero_grad()
        tot_tok = float(batch["mask"].sum().item())
        for s0 in range(0, 8, mb):
            s1 = s0 + mb
            lp, _ent = actor.forward_log_probs(
                input_ids=batch["input_ids"][s0:s1],
                labels=batch["labels"][s0:s1],
                attention_mask=batch["attention_mask"][s0:s1],
                temperature=0.8,
                chunk_size=128,
                use_fused_chunked=chunked,
            )
            ratio = torch.exp(torch.clamp(lp - batch["old_logp"][s0:s1], -20.0, 20.0))
            loss = (
                -(
                    torch.minimum(
                        batch["advantages"][s0:s1] * ratio,
                        batch["advantages"][s0:s1] * torch.clamp(ratio, 0.8, 1.28),
                    )
                    * batch["mask"][s0:s1]
                ).sum()
                / tot_tok
            )
            loss.backward()
        opt.step()

        if not sleep_mode:
            sd = (
                export_merged_hf_state_dict(actor, target_dtype=torch.float16)
                if use_lora
                else {k: v.detach().to(torch.float16) for k, v in actor.state_dict().items()}
            )
            worker.sync_weights_inplace(sd)

        torch.cuda.synchronize()
        peak_mb = _peak_mb()
    except torch.OutOfMemoryError:
        oom = True
    finally:
        if worker is not None:
            worker.close()
        del worker, opt, actor
        _clear_cuda()

    return {
        "config": label,
        "peak_vram_mb": None if oom else round(peak_mb, 1),
        "oom": oom,
    }


def bench_vram_colocation_ablation(model_dir: str) -> list[dict]:
    """Measure isolated full-step peak VRAM on RTX 4070 in clean subprocess CUDA contexts."""
    results: list[dict] = []
    for idx in range(len(_VRAM_CONFIGS)):
        proc = subprocess.run(
            [sys.executable, __file__, "--_vram-worker", str(idx), "--model-dir", model_dir],
            capture_output=True,
            text=True,
            check=True,
        )
        rec = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("VRAM_JSON:"):
                rec = json.loads(line[len("VRAM_JSON:") :])
                break
        assert rec is not None, f"Missing VRAM_JSON for cfg {idx}: {proc.stdout}\n{proc.stderr}"
        results.append(rec)
        print(f"[VRAM Ablation] {rec}", flush=True)
    return results


def _zero_rank_worker(rank: int, world_size: int, port: int, stage: int, out_q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # Exact Qwen2.5-0.5B 24-layer x 7-projection LoRA rank=64 adapter parameter count (35.19M params)
        shapes = [
            (64, 896), (896, 64),   # q
            (64, 896), (128, 64),   # k
            (64, 896), (128, 64),   # v
            (64, 896), (896, 64),   # o
            (64, 896), (4864, 64),  # gate
            (64, 896), (4864, 64),  # up
            (64, 4864), (896, 64),  # down
        ]
        params: list[torch.nn.Parameter] = []
        torch.manual_seed(42)
        for _ in range(24):
            for sh in shapes:
                params.append(torch.nn.Parameter(torch.randn(sh, dtype=torch.bfloat16) * 0.01))

        opt = ZeROShardedAdamW(params, lr=1e-4, stage=stage, offload_to_cpu=False)

        def _fill_grads(step_i: int) -> None:
            for idx, p in enumerate(params):
                p.grad = torch.full_like(p.data, 0.001 * ((rank + 1) + (idx % 3)) / (step_i + 1))

        # Warmup
        _fill_grads(0)
        opt.step()

        times_ms: list[float] = []
        comm_bytes = 0
        for s in range(1, 4):
            _fill_grads(s)
            t0 = time.perf_counter()
            opt.step()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            comm_bytes = opt.comm_bytes_last_step

        _, state_bytes = opt.optimizer_state_bytes()
        if rank == 0:
            out_q.put(
                {
                    "world_size": world_size,
                    "stage": stage,
                    "total_trainable_params": opt.total_numel,
                    "per_rank_opt_state_mb": round(state_bytes / (1024.0 * 1024.0), 2),
                    "comm_mb_per_step": round(comm_bytes / (1024.0 * 1024.0), 2),
                    "step_ms": round(sum(times_ms) / len(times_ms), 2),
                }
            )
    finally:
        dist.destroy_process_group()


def bench_zero_multiprocess_scaling() -> list[dict]:
    """Benchmark ZeRO Stage-1 vs Stage-2 optimizer memory & comm over Gloo across 1, 2, 4 ranks."""
    rows: list[dict] = []
    ctx = mp.get_context("spawn")
    base_port = 29650
    for ws in (1, 2, 4):
        for stage in (1, 2):
            q = ctx.Queue()
            base_port += 1
            mp.spawn(
                _zero_rank_worker,
                args=(ws, base_port, stage, q),
                nprocs=ws,
                join=True,
            )
            rec = q.get()
            rows.append(rec)
            print(f"[ZeRO Gloo Scaling] {rec}", flush=True)
    return rows


def plot_systems_ablation(payload: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=160)

    # Panel A: 1-Step GRPO Latency Breakdown (stacked horizontal bar + percentages)
    sb = payload["stage_breakdown"]
    stages = [
        ("Rollout (W8A16 Paged)", sb["rollout_s"], "#2563eb"),
        ("LogProb (Triton Chunked)", sb["logprob_s"], "#0d9488"),
        ("Train Fwd+Bwd+Opt", sb["train_s"], "#7c3aed"),
        ("LoRA Merge + W8A16 Sync", sb["inplace_w8_sync_s"] + sb["lora_merge_overhead_s"], "#f59e0b"),
        ("Verifiable Reward", sb["reward_s"], "#10b981"),
    ]
    names_a = [s[0] for s in stages]
    vals_a = [s[1] for s in stages]
    cols_a = [s[2] for s in stages]
    y_a = list(range(len(stages)))
    bars_a = axes[0, 0].barh(y_a, vals_a, color=cols_a, height=0.58)
    axes[0, 0].set_yticks(y_a)
    axes[0, 0].set_yticklabels(names_a, fontsize=8.8)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Time per GRPO Step (seconds)")
    axes[0, 0].set_title(
        f"GRPO Step Latency (Qwen2.5-0.5B, 4x4 trajs, {sb['total_step_s']:.2f}s)",
        fontsize=10.8,
    )
    max_va = max(vals_a)
    axes[0, 0].set_xlim(0, max_va * 1.32)
    for bar, v in zip(bars_a, vals_a):
        pct = 100.0 * v / max(sb["total_step_s"], 1e-6)
        axes[0, 0].text(
            v + max_va * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}s ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
        )

    # Panel B: Flat vs Leader-Warmed APC Group Rollout
    apc = payload["apc_group_rollout"]
    x_b = list(range(len(apc)))
    w = 0.35
    flat_tps = [r["flat_tok_s"] for r in apc]
    warm_tps = [r["leader_warm_tok_s"] for r in apc]
    axes[0, 1].bar([x - w / 2 for x in x_b], flat_tps, width=w, color="#94a3b8", label="Flat Batch Admit")
    axes[0, 1].bar([x + w / 2 for x in x_b], warm_tps, width=w, color="#0d9488", label="Leader-Warmed APC")
    axes[0, 1].set_xticks(x_b)
    axes[0, 1].set_xticklabels([f"G={r['group_size']} ({r['total_seqs']} seqs)" for r in apc])
    axes[0, 1].set_ylabel("Rollout Throughput (tokens/s)")
    axes[0, 1].set_title("Group Rollout: Flat vs. Leader-Warmed APC", fontsize=10.8)
    axes[0, 1].legend(fontsize=8.5)
    max_tps = max(flat_tps + warm_tps)
    axes[0, 1].set_ylim(0, max_tps * 1.24)
    for i, r in enumerate(apc):
        axes[0, 1].text(
            i - w / 2,
            r["flat_tok_s"] + max_tps * 0.02,
            f"{r['flat_tok_s']:.0f}\n(hit {100*r['flat_apc_hit_rate']:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
        axes[0, 1].text(
            i + w / 2,
            r["leader_warm_tok_s"] + max_tps * 0.02,
            f"{r['leader_warm_tok_s']:.0f} ({r['throughput_speedup']:.2f}x)\n(hit {100*r['leader_warm_apc_hit_rate']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f766e",
        )

    # Panel C: Peak VRAM Colocation Ablation
    v_rows = payload["vram_colocation_ablation"]
    labels_c = [r["config"].split(". ", 1)[1] for r in v_rows]
    vals_c = [r["peak_vram_mb"] if not r["oom"] else 8188.0 for r in v_rows]
    cols_c = ["#fca5a5" if r["oom"] else c for r, c in zip(v_rows, ["#dc2626", "#f97316", "#2563eb", "#0d9488"])]
    y_c = list(range(len(v_rows)))
    bars_c = axes[1, 0].barh(y_c, vals_c, color=cols_c, height=0.56)
    for bar, r in zip(bars_c, v_rows):
        if r["oom"]:
            bar.set_hatch("//")
            bar.set_edgecolor("#dc2626")
    axes[1, 0].axvline(8188.0, color="#991b1b", linestyle="--", linewidth=1.2, label="8 GB RTX 4070 Limit")
    axes[1, 0].set_yticks(y_c)
    axes[1, 0].set_yticklabels(labels_c, fontsize=8.3)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Peak CUDA Allocated VRAM (MB)")
    axes[1, 0].set_title("Qwen2.5-0.5B RLVR Colocation Peak VRAM Ablation")
    axes[1, 0].legend(fontsize=8.3, loc="lower right")
    axes[1, 0].set_xlim(0, 9600.0)
    for bar, r in zip(bars_c, v_rows):
        if r["oom"]:
            axes[1, 0].text(
                380.0,
                bar.get_y() + bar.get_height() / 2,
                "OOM (> 8 GB WDDM limit)",
                va="center",
                ha="left",
                color="#991b1b",
                fontweight="bold",
                fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "#dc2626", "alpha": 0.92, "boxstyle": "round,pad=0.22"},
            )
        else:
            axes[1, 0].text(r["peak_vram_mb"] + 150.0, bar.get_y() + bar.get_height() / 2, f"{r['peak_vram_mb']:.0f} MB", va="center", ha="left", fontweight="bold", fontsize=8.5)

    # Panel D: Gloo ZeRO-1 vs ZeRO-2 Sharded Optimizer State Scaling
    z_rows = payload["zero_multiprocess_scaling"]
    s1_rows = [r for r in z_rows if r["stage"] == 1]
    s2_rows = [r for r in z_rows if r["stage"] == 2]
    ranks = [r["world_size"] for r in s1_rows]
    state_mb = [r["per_rank_opt_state_mb"] for r in s2_rows]
    comm_s1 = [r["comm_mb_per_step"] for r in s1_rows]
    comm_s2 = [r["comm_mb_per_step"] for r in s2_rows]

    x_d = list(range(len(ranks)))
    w_d = 0.27
    axes[1, 1].bar([x - w_d for x in x_d], state_mb, width=w_d, color="#2563eb", label="Opt State / Rank (MB)")
    axes[1, 1].bar(x_d, comm_s1, width=w_d, color="#f59e0b", label="ZeRO-1 Comm / Step (MB)")
    axes[1, 1].bar([x + w_d for x in x_d], comm_s2, width=w_d, color="#0d9488", label="ZeRO-2 Comm / Step (MB)")
    axes[1, 1].set_xticks(x_d)
    axes[1, 1].set_xticklabels([f"{r} Rank{'s' if r > 1 else ''}" for r in ranks])
    axes[1, 1].set_ylabel("Megabytes (MB) on 35.2M LoRA Params")
    axes[1, 1].set_title("Multi-Process Gloo ZeRO-1/2 State & Communication Scaling")
    axes[1, 1].legend(fontsize=8.2)
    max_d = max(state_mb + comm_s1 + comm_s2)
    axes[1, 1].set_ylim(0, max_d * 1.2)
    for i in x_d:
        axes[1, 1].text(i - w_d, state_mb[i] + max_d * 0.02, f"{state_mb[i]:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1d4ed8")
        axes[1, 1].text(i, comm_s1[i] + max_d * 0.02, f"{comm_s1[i]:.0f}", ha="center", va="bottom", fontsize=8.0)
        axes[1, 1].text(i + w_d, comm_s2[i] + max_d * 0.02, f"{comm_s2[i]:.0f}", ha="center", va="bottom", fontsize=8.0, color="#0f766e")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RLVR systems colocation, APC rollout, VRAM, and ZeRO scaling.")
    parser.add_argument("--model-dir", type=str, default="/root/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--_vram-worker", type=int, default=-1)
    parser.add_argument("--update-vram-only", action="store_true")
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "systems_ablation.json"
    png_path = out_dir / "systems_ablation.png"

    if args.replot_only and json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        plot_systems_ablation(payload, png_path)
        print(f"Replotted -> {png_path}", flush=True)
        return

    if args._vram_worker >= 0:
        rec = _run_single_vram_config(args._vram_worker, args.model_dir)
        print("VRAM_JSON:" + json.dumps(rec), flush=True)
        return

    # Run isolated VRAM subprocesses BEFORE initializing CUDA in parent process (zero host CUDA context overlap).
    vram_rows = bench_vram_colocation_ablation(args.model_dir)

    if args.update_vram_only and json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        payload["vram_colocation_ablation"] = vram_rows
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        plot_systems_ablation(payload, png_path)
        print(f"Updated VRAM -> {json_path} and {png_path}", flush=True)
        return

    from transformers import AutoTokenizer

    # Warmup GPU clocks to boost P0 cleanly
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w
    _clear_cuda()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=False)
    stage_res, apc_rows = bench_stage_breakdown_and_apc(args.model_dir, tokenizer)
    zero_rows = bench_zero_multiprocess_scaling()

    payload = {
        "hardware": torch.cuda.get_device_name(0),
        "model_dir": args.model_dir,
        "stage_breakdown": stage_res,
        "apc_group_rollout": apc_rows,
        "vram_colocation_ablation": vram_rows,
        "zero_multiprocess_scaling": zero_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_systems_ablation(payload, png_path)
    print(f"Saved -> {json_path} and {png_path}", flush=True)


if __name__ == "__main__":
    main()
